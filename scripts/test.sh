#!/bin/bash
# ReaCT Testing Script
#
# Example: Evaluate on fold 0 test set
# Adjust --data_dir, --folds_dir, --attr_file, --pretrained_dir to your local paths.

CUDA_VISIBLE_DEVICES=0 python test.py \
    --fold_id 0 \
    --use_npz \
    --fuse_text \
    --roi_x 320 --roi_y 320 --roi_z 64 \
    --pretrained_dir ./runs/react_fold0 \
    --pretrained_model_name model.pt \
    --exp_name react_fold0 \
    --data_dir /path/to/npz_data \
    --folds_dir /path/to/folds_5_split \
    --attr_file /path/to/patient_attributes.xlsx
