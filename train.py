"""
ReaCT Training Script.

Trains the ReaCT model (clinical text-guided 3D segmentation) using
NPZ-formatted CT data with fold-based cross-validation.

Usage:
    python train.py --fold_id 0 --use_npz --batch_size 1 --max_epochs 50 \
        --optim_lr 1e-4 --warmup_epochs 10 --save_checkpoint \
        --logdir my_experiment --roi_x 320 --roi_y 320 --roi_z 64 \
        --fuse_text --attr_file /path/to/patient_attributes.xlsx
"""

import argparse
import os
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.parallel
import torch.utils.data.distributed

from model import ReaCTNet
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from trainer import run_training
from utils.data_utils import get_loader

from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from monai.utils.enums import MetricReduction


parser = argparse.ArgumentParser(description="ReaCT training pipeline")

# Data
parser.add_argument("--data_dir", required=True, type=str, help="Directory containing NPZ files")
parser.add_argument("--folds_dir", required=True, type=str, help="Directory containing fold splits")
parser.add_argument("--attr_file", required=True, type=str, help="Path to patient attributes Excel file")
parser.add_argument("--fold_id", default=0, type=int, help="Fold ID for cross-validation (0-4)")
parser.add_argument("--use_npz", action="store_true", help="Use NPZ format data")
parser.add_argument("--preprocessed", action="store_true", help="Use preprocessed NPZ data (skip normalization)")
parser.add_argument("--training_ratio", default=1.0, type=float, help="Ratio of training data to use (0.0-1.0)")

# Model
parser.add_argument("--fuse_text", action="store_true", help="Enable clinical text fusion")
parser.add_argument("--use_fields", nargs='+', default=None, help="Clinical fields to use (default: all)")
parser.add_argument("--in_channels", default=1, type=int, help="Number of input channels")
parser.add_argument("--out_channels", default=2, type=int, help="Number of output channels")

# Training
parser.add_argument("--max_epochs", default=50, type=int, help="Max number of training epochs")
parser.add_argument("--batch_size", default=1, type=int, help="Batch size")
parser.add_argument("--optim_lr", default=1e-4, type=float, help="Learning rate")
parser.add_argument("--optim_name", default="adamw", type=str, choices=["adam", "adamw", "sgd"])
parser.add_argument("--reg_weight", default=1e-5, type=float, help="Weight decay")
parser.add_argument("--momentum", default=0.99, type=float, help="SGD momentum")
parser.add_argument("--noamp", action="store_true", help="Disable mixed precision training")
parser.add_argument("--warmup_epochs", default=10, type=int, help="Warmup epochs")
parser.add_argument("--lrschedule", default="warmup_cosine", type=str, choices=["warmup_cosine", "cosine_anneal"])
parser.add_argument("--val_every", default=1, type=int, help="Validation frequency (epochs)")
parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")

# Input geometry
parser.add_argument("--roi_x", default=320, type=int, help="ROI size in x")
parser.add_argument("--roi_y", default=320, type=int, help="ROI size in y")
parser.add_argument("--roi_z", default=64, type=int, help="ROI size in z")
parser.add_argument("--sw_batch_size", default=8, type=int, help="Sliding window batch size")
parser.add_argument("--infer_overlap", default=0.25, type=float, help="Sliding window inference overlap")

# Data augmentation
parser.add_argument("--RandFlipd_prob", default=0.2, type=float)
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float)
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float)
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float)

# Checkpoint
parser.add_argument("--checkpoint", default=None, help="Resume from checkpoint")
parser.add_argument("--save_checkpoint", action="store_true", help="Save checkpoints during training")
parser.add_argument("--logdir", default="test", type=str, help="Log directory name")

# Distributed
parser.add_argument("--distributed", action="store_true", help="Use distributed training")
parser.add_argument("--world_size", default=1, type=int)
parser.add_argument("--rank", default=0, type=int)
parser.add_argument("--dist-url", default="tcp://127.0.0.1:23466", type=str)
parser.add_argument("--dist-backend", default="nccl", type=str)
parser.add_argument("--workers", default=8, type=int, help="Dataloader workers")

# Misc
parser.add_argument("--use_normal_dataset", action="store_true", help="Use Dataset instead of CacheDataset")
parser.add_argument("--norm_name", default="instance", type=str)
parser.add_argument("--squared_dice", action="store_true", help="Use squared Dice loss")
parser.add_argument("--smooth_dr", default=1e-6, type=float)
parser.add_argument("--smooth_nr", default=0.0, type=float)


def main():
    args = parser.parse_args()
    args.amp = not args.noamp
    args.logdir = "./runs/" + args.logdir

    if args.distributed:
        args.ngpus_per_node = torch.cuda.device_count()
        print("Found total gpus", args.ngpus_per_node)
        args.world_size = args.ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=args.ngpus_per_node, args=(args,))
    else:
        main_worker(gpu=0, args=args)


def main_worker(gpu, args):
    if args.distributed:
        torch.multiprocessing.set_start_method("fork", force=True)
    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)
    args.gpu = gpu

    if args.distributed:
        args.rank = args.rank * args.ngpus_per_node + gpu
        dist.init_process_group(
            backend=args.dist_backend, init_method=args.dist_url,
            world_size=args.world_size, rank=args.rank,
        )
    torch.cuda.set_device(args.gpu)
    torch.backends.cudnn.benchmark = True
    args.test_mode = False

    # Data loader
    loader = get_loader(args)

    print(args.rank, " gpu", args.gpu)
    if args.rank == 0:
        print("Batch size is:", args.batch_size, "epochs", args.max_epochs)
    inf_size = [args.roi_x, args.roi_y, args.roi_z]

    # Model
    model = ReaCTNet(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=16,
        fuse_text=args.fuse_text,
        use_fields=args.use_fields,
        attr_file=args.attr_file,
    )

    print("------------------------------------------------------")
    print(f"--- ReaCT Model (fuse_text={args.fuse_text}) ---")
    print("------------------------------------------------------")

    # Loss, metrics, inferer
    if args.squared_dice:
        dice_loss = DiceCELoss(
            to_onehot_y=True, softmax=True, squared_pred=True,
            smooth_nr=args.smooth_nr, smooth_dr=args.smooth_dr,
        )
    else:
        dice_loss = DiceCELoss(to_onehot_y=True, softmax=True)

    post_label = AsDiscrete(to_onehot=True, n_classes=args.out_channels)
    post_pred = AsDiscrete(argmax=True, to_onehot=True, n_classes=args.out_channels)
    dice_acc = DiceMetric(include_background=False, reduction=MetricReduction.MEAN, get_not_nans=True)
    model_inferer = partial(
        sliding_window_inference,
        roi_size=inf_size,
        sw_batch_size=args.sw_batch_size,
        predictor=model,
        overlap=args.infer_overlap,
    )

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters:", pytorch_total_params)

    best_dice = 0
    start_epoch = 0

    # Load checkpoint
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model_dict = checkpoint["state_dict"]
            if "epoch" in checkpoint:
                start_epoch = checkpoint["epoch"]
            if "best_dice" in checkpoint:
                best_dice = checkpoint["best_dice"]
        else:
            model_dict = checkpoint

        missing_keys, unexpected_keys = model.load_state_dict(model_dict, strict=False)
        print(f"=> Loaded checkpoint: {args.checkpoint}")
        if missing_keys:
            print(f"  Missing keys: {len(missing_keys)}")
        if unexpected_keys:
            print(f"  Unexpected keys: {len(unexpected_keys)}")

    model.cuda(args.gpu)

    if args.distributed:
        torch.cuda.set_device(args.gpu)
        if args.norm_name == "batch":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], output_device=args.gpu,
        )

    # Optimizer
    if args.optim_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.optim_lr, weight_decay=args.reg_weight)
    elif args.optim_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.optim_lr, weight_decay=args.reg_weight)
    elif args.optim_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.optim_lr,
            momentum=args.momentum, nesterov=True, weight_decay=args.reg_weight,
        )

    # Scheduler
    if args.lrschedule == "warmup_cosine":
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.max_epochs,
        )
    elif args.lrschedule == "cosine_anneal":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
        if args.checkpoint is not None:
            scheduler.step(epoch=start_epoch)
    else:
        scheduler = None

    # Train
    accuracy = run_training(
        model=model,
        train_loader=loader[0],
        val_loader=loader[1],
        optimizer=optimizer,
        loss_func=dice_loss,
        acc_func=dice_acc,
        args=args,
        model_inferer=model_inferer,
        scheduler=scheduler,
        start_epoch=start_epoch,
        post_label=post_label,
        post_pred=post_pred,
    )
    return accuracy


if __name__ == "__main__":
    main()
