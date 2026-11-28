"""
ReaCT Training Loop.

Handles epoch-level training and validation with:
  - Mixed precision (AMP) training
  - Early stopping based on validation Dice
  - Best model checkpoint saving
  - TensorBoard logging
"""

import os
import shutil
import time

import numpy as np
import torch
import torch.nn.parallel
import torch.utils.data.distributed
from tensorboardX import SummaryWriter

try:
    from torch.cuda.amp import GradScaler, autocast as torch_autocast
    def autocast(device_type="cuda", enabled=True):
        return torch_autocast(enabled=enabled)
except ImportError:
    from torch.amp import GradScaler, autocast

from utils.utils import AverageMeter, distributed_all_gather


def train_epoch(model, loader, optimizer, scaler, epoch, loss_func, args, writer=None):
    """Run one training epoch."""
    model.train()
    start_time = time.time()
    run_loss = AverageMeter()

    for idx, batch_data in enumerate(loader):
        if isinstance(batch_data, list):
            data, target = batch_data
            case_name = None
        else:
            data, target = batch_data["image"], batch_data["label"]
            case_name = batch_data.get("case_name", None)

        data, target = data.cuda(args.rank), target.cuda(args.rank)

        for param in model.parameters():
            param.grad = None

        with autocast(device_type="cuda", enabled=args.amp):
            if args.fuse_text and case_name is not None:
                logits = model(data, case_name[0])
            else:
                logits = model(data)
            loss = loss_func(logits, target)

        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if args.distributed:
            loss_list = distributed_all_gather(
                [loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length,
            )
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0),
                n=args.batch_size * args.world_size,
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)

        if args.rank == 0:
            print(
                "Epoch {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                "loss: {:.4f}".format(run_loss.avg),
                "time {:.2f}s".format(time.time() - start_time),
            )

        if args.rank == 0 and writer is not None and not args.distributed:
            global_step = epoch * len(loader) + idx
            writer.add_scalar("step_loss", loss.item(), global_step)

        start_time = time.time()

    for param in model.parameters():
        param.grad = None

    return run_loss.avg, {}


def val_epoch(model, loader, epoch, acc_func, args, model_inferer=None,
              post_label=None, post_pred=None):
    """Run one validation epoch, computing Dice score."""
    model.eval()
    run_dice = AverageMeter()
    start_time = time.time()

    def dice_score_gpu(pred, target):
        smooth = 1e-5
        pred = pred.float()
        target = target.float()
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        return (2.0 * intersection + smooth) / (union + smooth)

    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if isinstance(batch_data, list):
                data, target = batch_data
                case_name = None
            else:
                data, target = batch_data["image"], batch_data["label"]
                case_name = batch_data.get("case_name", None)

            data, target = data.cuda(args.rank), target.cuda(args.rank)

            with autocast(device_type="cuda", enabled=args.amp):
                if args.fuse_text and case_name is not None:
                    logits = model(data, case_name)
                else:
                    if model_inferer is not None:
                        logits = model_inferer(data)
                    else:
                        logits = model(data)

            val_probs = torch.softmax(logits, 1)
            val_outputs = torch.argmax(val_probs, dim=1)

            pred_foreground = (val_outputs == 1)
            if target.dim() == 5:
                label_foreground = (target[:, 0] == 1)
            else:
                label_foreground = (target == 1)

            batch_dice_list = []
            for i in range(pred_foreground.shape[0]):
                sample_dice = dice_score_gpu(pred_foreground[i], label_foreground[i])
                batch_dice_list.append(sample_dice)
            avg_batch_dice = torch.stack(batch_dice_list).mean()

            if args.distributed:
                dice_list = distributed_all_gather(
                    [avg_batch_dice], out_numpy=True,
                    is_valid=idx < loader.sampler.valid_length,
                )[0]
                for d in dice_list:
                    run_dice.update(d, n=1)
            else:
                run_dice.update(avg_batch_dice.item(), n=1)

            if args.rank == 0:
                avg_dice = np.mean(run_dice.avg) if isinstance(run_dice.avg, np.ndarray) else run_dice.avg
                print(
                    "Val {}/{} {}/{} dice {:.4f} time {:.2f}s".format(
                        epoch, args.max_epochs, idx, len(loader), avg_dice,
                        time.time() - start_time,
                    )
                )
            start_time = time.time()

    return run_dice.avg


def save_checkpoint(model, epoch, args, filename="model.pt", best_dice=0,
                    optimizer=None, scheduler=None):
    """Save model checkpoint (trainable parameters only for ReaCT)."""
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()

    # Save only trainable parameters (frozen LLaMA weights are loaded from HuggingFace)
    trainable_state_dict = {}
    named_params = (
        model.named_parameters() if not args.distributed else model.module.named_parameters()
    )
    for name, param in named_params:
        if param.requires_grad:
            trainable_state_dict[name] = state_dict[name]

    named_buffers = (
        model.named_buffers() if not args.distributed else model.module.named_buffers()
    )
    for name, _ in named_buffers:
        if name in state_dict:
            trainable_state_dict[name] = state_dict[name]

    filename = os.path.join(args.logdir, filename)
    torch.save(trainable_state_dict, filename)

    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    print(f"Saved: {filename} ({file_size_mb:.1f} MB)")


def run_training(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_func,
    acc_func,
    args,
    model_inferer=None,
    scheduler=None,
    start_epoch=0,
    post_label=None,
    post_pred=None,
):
    """Main training loop with validation and early stopping."""
    writer = None
    if args.logdir is not None and args.rank == 0:
        writer = SummaryWriter(log_dir=args.logdir)
        print("Writing Tensorboard logs to", args.logdir)

    scaler = GradScaler() if args.amp else None
    val_dice_max = 0.0
    no_improve_rounds = 0

    for epoch in range(start_epoch, args.max_epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
            torch.distributed.barrier()
        print(args.rank, time.ctime(), "Epoch:", epoch)
        epoch_time = time.time()

        train_loss, _ = train_epoch(
            model, train_loader, optimizer, scaler=scaler, epoch=epoch,
            loss_func=loss_func, args=args,
            writer=writer if args.rank == 0 else None,
        )

        if args.rank == 0:
            print(
                "Final training  {}/{}".format(epoch, args.max_epochs - 1),
                "loss: {:.4f}".format(train_loss),
                "time {:.2f}s".format(time.time() - epoch_time),
            )
        if args.rank == 0 and writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)

        b_new_best = False
        if (epoch + 1) % args.val_every == 0:
            if args.distributed:
                torch.distributed.barrier()
            epoch_time = time.time()

            val_avg_dice = val_epoch(
                model, val_loader, epoch=epoch, acc_func=acc_func,
                model_inferer=model_inferer, args=args,
                post_label=post_label, post_pred=post_pred,
            )
            val_avg_dice = np.mean(val_avg_dice)

            if args.rank == 0:
                print(
                    "Final validation  {}/{} dice {:.4f} time {:.2f}s".format(
                        epoch, args.max_epochs - 1, val_avg_dice,
                        time.time() - epoch_time,
                    )
                )
                if writer is not None:
                    writer.add_scalar("val_dice", val_avg_dice, epoch)

                if val_avg_dice > val_dice_max:
                    print("new best ({:.6f} --> {:.6f}). ".format(val_dice_max, val_avg_dice))
                    val_dice_max = val_avg_dice
                    b_new_best = True
                    no_improve_rounds = 0
                    if args.logdir is not None and args.save_checkpoint:
                        save_checkpoint(
                            model, epoch, args, best_dice=val_dice_max,
                            optimizer=optimizer, scheduler=scheduler,
                        )
                else:
                    no_improve_rounds += 1
                    print(f"No improvement for {no_improve_rounds}/{args.patience} validations")

            if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                save_checkpoint(model, epoch, args, best_dice=val_dice_max,
                                filename="model_final.pt")
                if b_new_best:
                    print("Copying to model.pt new best model!")
                    shutil.copyfile(
                        os.path.join(args.logdir, "model_final.pt"),
                        os.path.join(args.logdir, "model.pt"),
                    )

            if no_improve_rounds >= args.patience:
                if args.rank == 0:
                    print(f"Early stopping after {args.patience} non-improving validations")
                break

        if scheduler is not None:
            scheduler.step()

    print("Training Finished! Best Dice:", val_dice_max)
    return val_dice_max
