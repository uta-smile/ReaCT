"""
Data loading utilities for ReaCT.

Provides NPZ-based dataloaders with MONAI transforms for
fold-based cross-validation on 3D medical image segmentation.
"""

import math
from pathlib import Path

import numpy as np
import torch
from monai import data, transforms
from monai.data.utils import list_data_collate


def custom_collate_fn(batch):
    """Custom collate that flattens nested case_name lists."""
    collated = list_data_collate(batch)

    if "case_name" in collated:
        case_names = collated["case_name"]
        if isinstance(case_names, list) and len(case_names) > 0:
            if isinstance(case_names[0], list):
                flattened = []
                for sublist in case_names:
                    if isinstance(sublist, list):
                        flattened.extend(sublist)
                    else:
                        flattened.append(sublist)
                collated["case_name"] = flattened

    return collated


class Sampler(torch.utils.data.Sampler):
    """Distributed sampler with optional even-split padding."""

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, make_even=True):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.shuffle = shuffle
        self.make_even = make_even
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        indices = list(range(len(self.dataset)))
        self.valid_length = len(indices[self.rank:self.total_size:self.num_replicas])

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        if self.make_even:
            if len(indices) < self.total_size:
                if self.total_size - len(indices) < len(indices):
                    indices += indices[:(self.total_size - len(indices))]
                else:
                    extra_ids = np.random.randint(low=0, high=len(indices), size=self.total_size - len(indices))
                    indices += [indices[ids] for ids in extra_ids]
            assert len(indices) == self.total_size
        indices = indices[self.rank:self.total_size:self.num_replicas]
        self.num_samples = len(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def get_loader(args):
    """
    Build train/val dataloaders from NPZ files with fold-based splits.

    Expected directory structure:
        args.data_dir/          <- NPZ files: {case_id}.npz
        args.folds_dir/
            fold{args.fold_id}/
                train.txt       <- one case_id per line
                valid.txt
                test.txt

    Args:
        args: Namespace with data_dir, folds_dir, fold_id, roi_x/y/z,
              batch_size, workers, distributed, training_ratio, etc.

    Returns:
        [train_loader, val_loader] for training, or test_loader for testing.
    """
    from .npz_transforms import LoadNPZd, ReplicateCaseNameForPatches

    npz_dir = args.data_dir
    preprocessed = getattr(args, 'preprocessed', False)
    folds_dir = Path(args.folds_dir)
    fold_dir = folds_dir / f"fold{args.fold_id}"

    print(f"Loading data from fold directory: {fold_dir}")

    if not fold_dir.exists():
        raise ValueError(f"Fold directory not found: {fold_dir}")

    train_list = fold_dir / "train.txt"
    val_list = fold_dir / "valid.txt"
    test_list = fold_dir / "test.txt"

    def load_sample_list(list_file, ratio=1.0):
        with open(list_file, 'r') as f:
            sample_ids = [line.strip() for line in f if line.strip()]

        if ratio < 1.0:
            import random
            random.seed(42)
            original_count = len(sample_ids)
            num_samples = max(1, int(original_count * ratio))
            sample_ids = random.sample(sample_ids, num_samples)
            print(f"Subsampled {num_samples}/{original_count} samples (ratio={ratio:.2%})")

        return [{"case_id": sid} for sid in sample_ids]

    # Training transforms
    train_transform = transforms.Compose([
        LoadNPZd(
            keys=["image", "label"],
            npz_dir=npz_dir,
            target_slices=64,
            target_size=(320, 320),
            preprocessed=preprocessed,
        ),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.SpatialPadd(
            keys=["image", "label"],
            spatial_size=(args.roi_x, args.roi_y, args.roi_z),
        ),
        transforms.RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=(args.roi_x, args.roi_y, args.roi_z),
            pos=1, neg=0.1, num_samples=1,
            image_key="image", image_threshold=0,
        ),
        ReplicateCaseNameForPatches(image_key="image", case_name_key="case_name"),
        transforms.RandFlipd(keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=0),
        transforms.RandFlipd(keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=1),
        transforms.RandFlipd(keys=["image", "label"], prob=args.RandFlipd_prob, spatial_axis=2),
        transforms.RandRotate90d(keys=["image", "label"], prob=args.RandRotate90d_prob, max_k=3),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=args.RandScaleIntensityd_prob),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=args.RandShiftIntensityd_prob),
        transforms.ToTensord(keys=["image", "label"]),
    ])

    # Validation / test transforms
    val_transform = transforms.Compose([
        LoadNPZd(
            keys=["image", "label"],
            npz_dir=npz_dir,
            target_slices=64,
            target_size=(320, 320),
            preprocessed=preprocessed,
        ),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.ToTensord(keys=["image", "label"]),
    ])

    if args.test_mode:
        eval_split = getattr(args, "eval_split", "test")
        if eval_split == "all":
            all_files = []
            for split_file in [train_list, val_list, test_list]:
                if split_file.exists():
                    all_files.extend(load_sample_list(split_file))
            test_files = all_files
        elif eval_split == "train":
            test_files = load_sample_list(train_list)
        elif eval_split == "valid":
            test_files = load_sample_list(val_list)
        else:
            test_files = load_sample_list(test_list)

        print(f"Loading {eval_split} set from fold{args.fold_id} ({len(test_files)} samples)")

        test_ds = data.Dataset(data=test_files, transform=val_transform)
        test_sampler = Sampler(test_ds, shuffle=False) if args.distributed else None
        test_loader = data.DataLoader(
            test_ds, batch_size=1, shuffle=False,
            num_workers=args.workers, sampler=test_sampler,
            pin_memory=True, persistent_workers=args.workers > 0,
        )
        return test_loader
    else:
        training_ratio = getattr(args, 'training_ratio', 1.0)
        train_files = load_sample_list(train_list, ratio=training_ratio)
        val_files = load_sample_list(val_list)

        print(f"Training samples: {len(train_files)} (ratio={training_ratio:.2%})")
        print(f"Validation samples: {len(val_files)}")

        if getattr(args, 'use_normal_dataset', False):
            train_ds = data.Dataset(data=train_files, transform=train_transform)
        else:
            train_ds = data.CacheDataset(
                data=train_files, transform=train_transform,
                cache_num=24, cache_rate=1.0, num_workers=args.workers,
            )

        train_sampler = Sampler(train_ds) if args.distributed else None
        train_loader = data.DataLoader(
            train_ds, batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.workers, sampler=train_sampler,
            pin_memory=True, collate_fn=custom_collate_fn,
        )

        val_ds = data.Dataset(data=val_files, transform=val_transform)
        val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
        val_loader = data.DataLoader(
            val_ds, batch_size=1, shuffle=False,
            num_workers=args.workers, sampler=val_sampler,
            pin_memory=True, collate_fn=custom_collate_fn,
        )

        return [train_loader, val_loader]
