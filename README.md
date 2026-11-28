# ReaCT: Clinical Text-Guided 3D Medical Image Segmentation

Implementation for the MIDL 2026 paper **Guideline-Informed MLLM Reasoning for Pathology-Aware Postoperative Prostate CTV Segmentation**.

[Paper (PMLR)](https://proceedings.mlr.press/v315/wu26b.html) · [PDF](https://raw.githubusercontent.com/mlresearch/v315/main/assets/wu26b/wu26b.pdf) · [Citation](#citation)

ReaCT integrates clinical text attributes (e.g., pathological staging, Gleason score) with 3D CT imaging for improved segmentation. It leverages a pre-trained multi-modal medical language model (M3D-LaMed, LLaMA-2-7B + M3D ViT) to encode clinical context and fuses it into a 3D UNet segmentation backbone via bidirectional cross-attention.

## Architecture

```
                          Patient Attributes (Excel)
                                    |
                                    v
CT Image [B,1,H,W,D] -----> M3DTextImageEncoder
   |                         (LLaMA-2-7B + LoRA + M3D ViT)
   |                                    |
   |                            Per-attribute <SEG>
   |                          token features [B,P,4096]
   |                                    |
   v                                    v
Encoder (ResidualUnit x5)     txt2vis projectors (Linear)
   |                                    |
   |--- Level 0 (16ch)  <--TwoWayTransformer-->  text_proj_0
   |--- Level 1 (32ch)  <--TwoWayTransformer-->  text_proj_1
   |--- Level 2 (64ch)  <--TwoWayTransformer-->  text_proj_2
   |--- Level 3 (128ch) <--TwoWayTransformer-->  text_proj_3
   |--- Level 4 (256ch) <--TwoWayTransformer-->  text_proj_4
   |                                    
   v                                    
Decoder (UpSample + Skip Connections)
   |
   v
Segmentation Output [B, 2, H, W, D]
```

### Key Components

| Module | File | Description |
|--------|------|-------------|
| **ReaCTNet** | `model/react_net.py` | Main model: 3D UNet encoder-decoder with text fusion at all 5 levels |
| **M3DTextImageEncoder** | `model/text_image_encoder.py` | Multi-modal encoder: M3D ViT extracts image features, LLaMA-2-7B (with LoRA) jointly encodes image tokens + clinical text, outputs per-attribute `<SEG>` token embeddings |
| **TwoWayTransformer** | `model/two_way_transformer.py` | Bidirectional cross-attention (adapted from SAM) for text-image feature fusion |
| **Data Loading** | `utils/data_utils.py` | NPZ dataloader with fold-based cross-validation |
| **NPZ Transforms** | `utils/npz_transforms.py` | MONAI-compatible transforms: center-crop, slice selection, normalization |
| **Trainer** | `trainer.py` | Training loop with AMP, early stopping, TensorBoard logging |

## Pipeline

### 1. Data Preprocessing

Input data should be stored as `.npz` files, each containing:

```python
{
    "image": np.ndarray,  # CT volume [D, H, W], raw HU values
    "label": np.ndarray,  # Binary segmentation mask [D, H, W]
}
```

During loading (`LoadNPZd`), the following preprocessing is applied:
1. Find the center slice of the segmentation mask
2. Crop 64 slices around the center along the depth axis
3. Center-crop (or pad) H, W to 320 x 320
4. Normalize: `image / 1000.0`
5. Transpose: `[D, H, W] -> [H, W, D]` (MONAI convention)

### 2. Training

```bash
bash scripts/train.sh
```

Key training details:
- **Loss**: DiceCE Loss (Dice + Cross-Entropy)
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-5)
- **LR Schedule**: Linear warmup (10 epochs) + Cosine annealing
- **Augmentation**: Random flip, rotate90, intensity scale/shift
- **Early stopping**: Patience = 10 validation rounds without improvement
- **Checkpointing**: Only trainable parameters are saved (frozen LLaMA weights loaded from HuggingFace at runtime)

### 3. Testing

```bash
bash scripts/test.sh
```

Evaluation metrics (per-case and summary):
- **Dice Score**: Volumetric overlap
- **HD95**: 95th percentile Hausdorff Distance
- **IoU** (Jaccard): Intersection over Union
- **ASSD**: Average Symmetric Surface Distance

Results are saved to `./outputs/<exp_name>/inference_metrics.csv`.

## Data Format

> **Note**: The clinical dataset used in this work cannot be publicly released due to patient privacy restrictions.

To use your own data, prepare:

1. **NPZ files** (`data_dir/{case_id}.npz`): Each file contains `image` and `label` arrays.

2. **Fold splits** (`folds_dir/fold{0-4}/`): Text files listing case IDs.
   ```
   folds_dir/
     fold0/
       train.txt    # one case_id per line
       valid.txt
       test.txt
     fold1/
       ...
   ```

3. **Patient attributes** (`attr_file`): An Excel file (`.xlsx`) with columns:
   ```
   Filename | Stage | Gleason Score | Extraprostatic Extension | Seminal Vesicle Invasion | Surgical Margin | Lymph Node Status
   ```
   - `Filename`: `{case_id}.txt`
   - Each clinical field contains the attribute value (or `"Unknown"` if missing)

## Project Structure

```
ReaCT/
├── train.py                 # Training entry point
├── test.py                  # Testing entry point
├── trainer.py               # Training/validation loop
├── model/
│   ├── __init__.py
│   ├── react_net.py         # ReaCTNet (main model)
│   ├── text_image_encoder.py  # M3DTextImageEncoder
│   └── two_way_transformer.py # TwoWayTransformer (SAM-based)
├── utils/
│   ├── __init__.py
│   ├── data_utils.py        # Dataloaders
│   ├── npz_transforms.py    # NPZ loading transforms
│   └── utils.py             # Dice, resampling, meters
├── optimizers/
│   ├── __init__.py
│   └── lr_scheduler.py      # LinearWarmupCosineAnnealingLR
├── scripts/
│   ├── train.sh             # Example training command
│   └── test.sh              # Example testing command
├── requirements.txt
└── README.md
```

## Environment Setup

```bash
conda create -n react python=3.10
conda activate react
pip install -r requirements.txt
```

The M3D-LaMed model weights will be automatically downloaded from HuggingFace on first run:
- Model: `GoodBaiBai88/M3D-LaMed-Llama-2-7B`
- Requires ~14 GB GPU memory for inference, ~24 GB for training (with AMP)

## Citation

If you use this code, please cite the MIDL 2026 paper.

```bibtex
@InProceedings{pmlr-v315-wu26b,
  title     = {Guideline-Informed {MLLM} Reasoning for Pathology-Aware Postoperative Prostate {CTV} Segmentation},
  author    = {Wu, Yinhao and Zhao, Hengrui and Li, Haiqing and Zhong, Wenliang and Ma, Hehuan and Guo, Yuzhi and Nguyen, Dan and Yang, Daniel and Jiang, Steve and Huang, Junzhou},
  booktitle = {Proceedings of The 9th International Conference on Medical Imaging with Deep Learning},
  pages     = {1004--1028},
  year      = {2026},
  editor    = {Huo, Yuankai and Gao, Mingchen and Kuo, Chang-Fu and Jin, Yueming and Deng, Ruining},
  volume    = {315},
  series    = {Proceedings of Machine Learning Research},
  month     = {08--10 Jul},
  publisher = {PMLR},
  pdf       = {https://raw.githubusercontent.com/mlresearch/v315/main/assets/wu26b/wu26b.pdf},
  url       = {https://proceedings.mlr.press/v315/wu26b.html}
}
```

## Acknowledgments

- [M3D-LaMed](https://github.com/BAAI-DCAI/M3D) for the multi-modal medical LLM backbone
- [MONAI](https://monai.io/) for medical imaging deep learning framework
- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) for the TwoWayTransformer architecture
