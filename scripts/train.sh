#!/bin/bash
# ReaCT Training Script
#
# Example: Train on fold 0 with text fusion enabled
# Adjust --data_dir, --folds_dir, --attr_file to your local paths.

CUDA_VISIBLE_DEVICES=0 python train.py \
    --fold_id 0 \
    --use_npz \
    --batch_size 1 \
    --max_epochs 50 \
    --optim_lr 1e-4 \
    --warmup_epochs 10 \
    --save_checkpoint \
    --logdir react_fold0 \
    --roi_x 320 --roi_y 320 --roi_z 64 \
    --fuse_text \
    --data_dir /path/to/npz_data \
    --folds_dir /path/to/folds_5_split \
    --attr_file /path/to/patient_attributes.xlsx
