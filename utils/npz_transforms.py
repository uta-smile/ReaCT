"""
Custom MONAI transforms for loading NPZ data files.

Each NPZ file should contain:
  - 'image': CT volume [D, H, W]
  - 'label' or 'mask': Segmentation mask [D, H, W]

Preprocessing pipeline:
  1. Find mask center slice (midpoint of first/last nonzero slices)
  2. Crop target_slices slices around center
  3. Center-crop H, W to target_size (pad if smaller)
  4. Normalize image by dividing by 1000
  5. Transpose [D, H, W] -> [H, W, D] (MONAI convention)
"""

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform


class LoadNPZd(MapTransform):
    """Load and preprocess NPZ files for image and label.

    Args:
        keys: Keys to load ('image', 'label').
        npz_dir: Directory containing NPZ files.
        target_slices: Number of slices to crop along depth axis.
        target_size: (H, W) target spatial size.
        preprocessed: If True, skip cropping/normalization.
    """

    def __init__(
        self,
        keys: KeysCollection,
        npz_dir: str,
        target_slices: int = 64,
        target_size: tuple = (320, 320),
        preprocessed: bool = False,
    ):
        super().__init__(keys)
        self.npz_dir = npz_dir
        self.target_slices = target_slices
        self.target_size = target_size
        self.preprocessed = preprocessed

    def find_center_slice(self, mask):
        for i in range(mask.shape[0]):
            if mask[i].sum() > 10:
                start_slice = i
                break
        else:
            start_slice = 0

        for i in range(mask.shape[0]):
            if mask[-i - 1].sum() > 10:
                end_slice = mask.shape[0] - i
                break
        else:
            end_slice = mask.shape[0]

        return (start_slice + end_slice) // 2

    def crop_center_slices(self, volume, center_slice, num_slices):
        D = volume.shape[0]
        start = center_slice - num_slices // 2
        end = start + num_slices

        if start < 0:
            start = 0
            end = start + num_slices
        elif end > D:
            end = D
            start = end - num_slices

        if start < 0:
            start = 0
            end = D

        return volume[start:end]

    def center_crop_2d(self, volume, target_h, target_w):
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {volume.shape}")
        _, H, W = volume.shape

        if H > target_h:
            start_h = (H - target_h) // 2
            volume = volume[:, start_h:start_h + target_h, :]
        elif H < target_h:
            pad_h = target_h - H
            pad_before = pad_h // 2
            pad_after = pad_h - pad_before
            volume = np.pad(volume, ((0, 0), (pad_before, pad_after), (0, 0)), mode='constant')

        _, H, W = volume.shape
        if W > target_w:
            start_w = (W - target_w) // 2
            volume = volume[:, :, start_w:start_w + target_w]
        elif W < target_w:
            pad_w = target_w - W
            pad_before = pad_w // 2
            pad_after = pad_w - pad_before
            volume = np.pad(volume, ((0, 0), (0, 0), (pad_before, pad_after)), mode='constant')

        return volume

    def __call__(self, data):
        d = dict(data)
        case_id = d.get("case_id") or d.get("image")

        npz_path = f"{self.npz_dir}/{case_id}.npz"
        npz_data = np.load(npz_path)

        img = npz_data['image']
        if 'label' in npz_data:
            mask = npz_data['label']
        elif 'mask' in npz_data:
            mask = npz_data['mask']
        else:
            raise KeyError(f"No 'label' or 'mask' found in {npz_path}")

        if self.preprocessed:
            mean = img.mean()
            std = img.std()
            if std > 0:
                img = (img - mean) / std
        else:
            mask = mask.clip(0, 1).round()

            center_slice = self.find_center_slice(mask)

            img = self.crop_center_slices(img, center_slice, self.target_slices)
            mask = self.crop_center_slices(mask, center_slice, self.target_slices)

            target_h, target_w = self.target_size
            img = self.center_crop_2d(img, target_h, target_w)
            mask = self.center_crop_2d(mask, target_h, target_w)

            img = img / 1000.0

            img = img.transpose(1, 2, 0)    # [D, H, W] -> [H, W, D]
            mask = mask.transpose(1, 2, 0)

        img = img.astype(np.float32)
        mask = mask.astype(np.float32)

        if "image" in self.keys:
            d["image"] = img
            d["image_meta_dict"] = {
                "filename_or_obj": npz_path,
                "spatial_shape": img.shape,
                "original_channel_dim": "no_channel",
            }

        if "label" in self.keys:
            d["label"] = mask
            d["label_meta_dict"] = {
                "filename_or_obj": npz_path,
                "spatial_shape": mask.shape,
                "original_channel_dim": "no_channel",
            }

        d["case_name"] = case_id

        return d


class ReplicateCaseNameForPatches(MapTransform):
    """Replicate case_name to match the number of patches from RandCropByPosNegLabeld."""

    def __init__(self, image_key="image", case_name_key="case_name"):
        super().__init__([image_key, case_name_key])
        self.image_key = image_key
        self.case_name_key = case_name_key

    def __call__(self, data):
        d = dict(data)

        if self.case_name_key not in d:
            return d

        if self.image_key in d:
            image = d[self.image_key]
            if isinstance(image, (np.ndarray, torch.Tensor)):
                num_patches = image.shape[0]
                case_name = d[self.case_name_key]
                if not isinstance(case_name, (list, tuple)):
                    d[self.case_name_key] = [case_name] * num_patches

        return d
