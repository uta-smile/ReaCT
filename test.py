"""
ReaCT Testing Script.

Evaluates a trained ReaCT model on test data, computing per-case and
summary metrics (Dice, HD95, IoU, ASSD).

Usage:
    python test.py --fold_id 0 --use_npz --fuse_text \
        --pretrained_dir ./runs/my_experiment --pretrained_model_name model.pt \
        --exp_name my_experiment --attr_file /path/to/patient_attributes.xlsx
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from medpy import metric

from model import ReaCTNet
from utils.data_utils import get_loader
from utils.utils import dice

from monai.inferers import sliding_window_inference


parser = argparse.ArgumentParser(description="ReaCT evaluation pipeline")

# Data
parser.add_argument("--data_dir", required=True, type=str, help="Directory containing NPZ files")
parser.add_argument("--folds_dir", required=True, type=str, help="Directory containing fold splits")
parser.add_argument("--attr_file", required=True, type=str, help="Path to patient attributes Excel file")
parser.add_argument("--fold_id", default=0, type=int, help="Fold ID for cross-validation (0-4)")
parser.add_argument("--use_npz", action="store_true", help="Use NPZ format data")
parser.add_argument("--preprocessed", action="store_true", help="Use preprocessed NPZ data")
parser.add_argument("--eval_split", default="test", type=str, choices=["train", "valid", "test", "all"])

# Model
parser.add_argument("--fuse_text", action="store_true", help="Enable clinical text fusion")
parser.add_argument("--use_fields", type=str, nargs="+", default=None)
parser.add_argument("--in_channels", default=1, type=int)
parser.add_argument("--out_channels", default=2, type=int)

# Checkpoint
parser.add_argument("--pretrained_dir", required=True, type=str, help="Directory containing model checkpoint")
parser.add_argument("--pretrained_model_name", default="model.pt", type=str)
parser.add_argument("--exp_name", default="react_test", type=str, help="Experiment name for output directory")

# Input geometry
parser.add_argument("--roi_x", default=320, type=int)
parser.add_argument("--roi_y", default=320, type=int)
parser.add_argument("--roi_z", default=64, type=int)
parser.add_argument("--infer_overlap", default=0.5, type=float)

# Misc
parser.add_argument("--workers", default=8, type=int)
parser.add_argument("--batch_size", default=1, type=int)
parser.add_argument("--test_cases", type=str, nargs="+", default=None, help="Specific cases to test")
parser.add_argument("--distributed", action="store_true")

# Unused but required by data_utils
parser.add_argument("--RandFlipd_prob", default=0.2, type=float)
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float)
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float)
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float)


def main():
    args = parser.parse_args()
    args.test_mode = True

    output_directory = "./outputs/" + args.exp_name
    os.makedirs(output_directory, exist_ok=True)

    metrics_txt = os.path.join(output_directory, "inference_metrics.txt")
    metrics_csv = os.path.join(output_directory, "inference_metrics.csv")

    # Data loader
    val_loader = get_loader(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_pth = os.path.join(args.pretrained_dir, args.pretrained_model_name)

    # Model
    model = ReaCTNet(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=16,
        fuse_text=args.fuse_text,
        use_fields=args.use_fields,
        attr_file=args.attr_file,
    )

    # Load checkpoint
    checkpoint = torch.load(pretrained_pth, weights_only=False, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model_dict = checkpoint["state_dict"]
    else:
        model_dict = checkpoint

    missing_keys, unexpected_keys = model.load_state_dict(model_dict, strict=False)
    print(f"=> Loaded checkpoint: {pretrained_pth}")
    if missing_keys:
        print(f"   Missing keys: {len(missing_keys)}")
    if unexpected_keys:
        print(f"   Unexpected keys: {len(unexpected_keys)}")

    model.eval()
    model.to(device)

    inf_size = [args.roi_x, args.roi_y, args.roi_z]

    dice_list_case = []
    hd95_list_case = []
    iou_list_case = []
    assd_list_case = []
    csv_rows = []

    with open(metrics_txt, "w") as metrics_file:
        metrics_file.write("case,dice,hd95,iou,assd\n")

        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                val_inputs = batch["image"].to(device)
                val_labels = batch["label"].to(device)

                if "case_name" in batch:
                    img_name = batch["case_name"][0] if isinstance(batch["case_name"], list) else batch["case_name"]
                else:
                    img_name = batch["image_meta_dict"]["filename_or_obj"][0].split("/")[-1]

                if args.test_cases is not None:
                    case_id = img_name.replace(".nii.gz", "").replace(".npz", "")
                    if case_id not in args.test_cases:
                        continue

                print(f"Inference on case {img_name}")
                t_start = time.time()

                # ReaCT uses direct forward (not sliding window) when text is fused
                if args.fuse_text and "case_name" in batch:
                    val_outputs = model(val_inputs, batch["case_name"])
                else:
                    val_outputs = sliding_window_inference(
                        val_inputs, inf_size, 4, model,
                        overlap=args.infer_overlap, mode="gaussian",
                    )

                val_outputs_soft = torch.softmax(val_outputs, 1)
                val_outputs_argmax = torch.argmax(val_outputs_soft, dim=1)

                val_outputs_np = val_outputs_argmax.cpu().numpy().astype(np.uint8)[0]
                val_labels_np = val_labels.cpu().numpy()[0, 0]

                pred_binary = (val_outputs_np == 1)
                label_binary = (val_labels_np == 1)
                is_valid = pred_binary.any() and label_binary.any()

                organ_dice = dice(val_outputs_np, val_labels_np)
                hd95_score = metric.binary.hd95(val_outputs_np, val_labels_np) if is_valid else float("nan")
                iou_score = metric.binary.jc(val_outputs_np, val_labels_np) if is_valid else float("nan")
                assd_score = metric.binary.assd(val_outputs_np, val_labels_np) if is_valid else float("nan")

                dice_list_case.append(organ_dice)
                hd95_list_case.append(hd95_score)
                iou_list_case.append(iou_score)
                assd_list_case.append(assd_score)

                t_total = time.time() - t_start
                print(f"{img_name}\tDice={organ_dice:.4f}\tIoU={iou_score:.4f}\t"
                      f"HD95={hd95_score:.2f}\tASSD={assd_score:.4f}\t[{t_total:.2f}s]")

                metrics_file.write(
                    f"{img_name},{organ_dice:.4f},{hd95_score:.4f},{iou_score:.4f},{assd_score:.4f}\n"
                )
                csv_rows.append({
                    "case": img_name,
                    "dice": organ_dice,
                    "hd95": hd95_score,
                    "iou": iou_score,
                    "assd": assd_score,
                })

        # Summary
        def safe_mean(lst):
            v = [x for x in lst if x is not None and not np.isnan(x)]
            return float(np.mean(v)) if v else float("nan")

        def safe_std(lst):
            v = [x for x in lst if x is not None and not np.isnan(x)]
            return float(np.std(v)) if v else float("nan")

        summary = (
            f"\nOverall Dice: mean={safe_mean(dice_list_case):.4f}, std={safe_std(dice_list_case):.4f}\n"
            f"Overall IoU:  mean={safe_mean(iou_list_case):.4f},  std={safe_std(iou_list_case):.4f}\n"
            f"Overall HD95: mean={safe_mean(hd95_list_case):.2f},  std={safe_std(hd95_list_case):.2f}\n"
            f"Overall ASSD: mean={safe_mean(assd_list_case):.4f},  std={safe_std(assd_list_case):.4f}\n"
        )
        print(summary)
        metrics_file.write(summary)

    if csv_rows:
        fieldnames = ["case", "dice", "hd95", "iou", "assd"]
        avg_row = {"case": "AVERAGE"}
        std_row = {"case": "STD"}
        for k in fieldnames[1:]:
            vals = [r[k] for r in csv_rows]
            avg_row[k] = safe_mean(vals)
            std_row[k] = safe_std(vals)

        with open(metrics_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(avg_row)
            writer.writerow(std_row)
            for r in csv_rows:
                writer.writerow(r)

    print(f"Saved: {metrics_txt}")
    print(f"Saved: {metrics_csv}")


if __name__ == "__main__":
    main()
