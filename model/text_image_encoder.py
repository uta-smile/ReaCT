"""
M3D Text-Image Encoder for ReaCT.

Encodes clinical text attributes and CT image patches into a shared
representation space using LLaMA-2-7B with LoRA adapters and M3D ViT.

Key components:
  - M3D ViT: Extracts 3D image patch features from CT volumes.
  - SpatialPoolingProjector: Projects ViT features into LLaMA embedding space.
  - LLaMA-2-7B + LoRA: Jointly encodes image tokens and clinical text,
    producing per-attribute <SEG> token embeddings for downstream fusion.
"""

import math

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .two_way_transformer import TwoWayTransformer


class SpatialPoolingProjector(nn.Module):
    """Projects M3D ViT features into LLaMA embedding space with spatial pooling.

    Takes [B, 2048, 768] ViT features, pools spatially (4x2x2),
    then projects to LLaMA hidden dim (4096), yielding [B, 128, 4096].
    """

    def __init__(self, in_dim=768, out_dim=4096, pooling_size=(4, 2, 2)):
        super().__init__()
        self.pooling_size = pooling_size
        self.pre_norm = nn.LayerNorm(in_dim)
        self.projector = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.post_norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.pre_norm(x)
        B, N, d = x.shape
        assert N == 8 * 16 * 16, f"Expected N=2048, got {N}"
        x = rearrange(x, "b (pz py px) d -> b d pz py px", pz=8, py=16, px=16)
        x = F.avg_pool3d(x, kernel_size=self.pooling_size, stride=self.pooling_size)
        x = rearrange(x, "b d pz py px -> b (pz py px) d")
        x = self.projector(x)
        x = self.post_norm(x)
        return x


class M3DTextImageEncoder(nn.Module):
    """Multi-modal encoder that fuses clinical text with CT image features.

    Uses M3D-LaMed (LLaMA-2-7B + M3D ViT) as the backbone. For each patient,
    clinical attributes (e.g., Stage, Gleason Score) are encoded as separate
    text sequences with attribute-specific <SEG> tokens. The final hidden state
    at each <SEG> token position serves as the attribute-level representation.

    Args:
        model_name: HuggingFace model name for M3D-LaMed.
        max_length: Maximum token length for text encoding.
        use_lora: Whether to apply LoRA adapters to the LLM.
        attr_file: Path to the patient attributes Excel file.
        clinical_fields: List of clinical attribute field names.
    """

    def __init__(
        self,
        model_name="GoodBaiBai88/M3D-LaMed-Llama-2-7B",
        max_length=128,
        use_lora=True,
        attr_file=None,
        clinical_fields=None,
    ):
        super().__init__()
        self.llm = True
        self.max_length = max_length

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        # Clinical attribute fields
        self.fields = clinical_fields or [
            "Stage",
            "Gleason Score",
            "Extraprostatic Extension",
            "Seminal Vesicle Invasion",
            "Surgical Margin",
            "Lymph Node Status",
        ]

        # Per-attribute <SEG> tokens
        self.seg_tokens = {
            field: f"<SEG_{field.replace(' ', '_').upper()}>"
            for field in self.fields
        }

        self.tokenizer.add_special_tokens({
            "additional_special_tokens": list(self.seg_tokens.values()) + ["<im_patch>"]
        })

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Base model (LLaMA + LoRA)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if use_lora:
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            print("Applying LoRA adapters...\n  LoRA config:", lora_cfg)
            base_model = get_peft_model(base_model, lora_cfg)
        else:
            print("Not using LoRA, all model weights are frozen.")

        # Freeze segmentation module (prevent conflicts)
        for p in base_model.model.model.seg_module.parameters():
            p.requires_grad = False

        self.base_model = base_model
        self.transformer = base_model.model
        self.vision_tower = base_model.model.model.vision_tower

        # Projector (image -> LLaMA space)
        self.projector = SpatialPoolingProjector(in_dim=768, out_dim=4096, pooling_size=(4, 2, 2))

        # Token ID mappings (before resize)
        self.im_patch_id = self.tokenizer.convert_tokens_to_ids("<im_patch>")
        self.seg_token_ids = {
            f: self.tokenizer.convert_tokens_to_ids(tok)
            for f, tok in self.seg_tokens.items()
        }
        self.seg_token_id_original = self.tokenizer.convert_tokens_to_ids("<SEG>")

        # Resize embeddings for new special tokens
        old_vocab_size = len(self.transformer.model.embed_tokens.weight)
        tokenizer_size = len(self.tokenizer)
        self.transformer.resize_token_embeddings(tokenizer_size)
        new_vocab_size = len(self.transformer.model.embed_tokens.weight)

        self.token_embedding = self.transformer.model.embed_tokens
        self.hidden_dim = self.transformer.config.hidden_size

        # Initialize new token embeddings with reduced variance
        if new_vocab_size > old_vocab_size:
            old_embeds = self.transformer.model.embed_tokens.weight[:old_vocab_size].data
            mean_norm = old_embeds.norm(dim=1).mean().item()

            with torch.no_grad():
                for i in range(old_vocab_size, new_vocab_size):
                    nn.init.xavier_uniform_(
                        self.transformer.model.embed_tokens.weight[i:i + 1],
                        gain=0.1,
                    )
                    current_norm = self.transformer.model.embed_tokens.weight[i].norm().item()
                    self.transformer.model.embed_tokens.weight[i].mul_(
                        mean_norm * 0.5 / (current_norm + 1e-8)
                    )

            print(f"Initialized {new_vocab_size - old_vocab_size} new token embeddings")

        # Patient attributes
        if attr_file is not None:
            self.attr_df = pd.read_excel(attr_file)
            print(f"Loaded patient attributes from: {attr_file}")
        else:
            self.attr_df = None
            print("WARNING: No attribute file provided. "
                  "Call set_attributes() before training.")

    def set_attributes(self, attr_file):
        """Load patient attributes from an Excel file after initialization."""
        self.attr_df = pd.read_excel(attr_file)
        print(f"Loaded patient attributes from: {attr_file}")

    def forward(
        self,
        case_name,
        image_tensor,
        use_fields=None,
        use_text=True,
        use_image_features=True,
    ):
        """
        Args:
            case_name: List of patient ID strings, one per batch element.
            image_tensor: [B, 1, H, W, D] CT image patch.
            use_fields: Which clinical fields to use (default: all).
            use_text: Whether to include text attributes (False = image-only).
            use_image_features: Whether to include M3D ViT image features.

        Returns:
            out: [B, max_attrs, hidden_dim] per-attribute <SEG> token features.
        """
        device = next(self.parameters()).device
        B = image_tensor.size(0)

        # --- Image feature extraction ---
        if use_image_features:
            image_tensor = image_tensor.to(device)

            # [B, C, H, W, D] -> [B, C, D, H, W]
            if image_tensor.dim() == 5:
                image_tensor = image_tensor.permute(0, 1, 4, 2, 3)

            # Interpolate to M3D ViT expected size (32 x 256 x 256)
            img_downsampled = F.interpolate(
                image_tensor,
                size=(32, 256, 256),
                mode="trilinear",
                align_corners=False,
            )

            img_feats = self.vision_tower(img_downsampled)  # [B, 2048, 768]

            if next(self.projector.parameters()).device != img_feats.device:
                self.projector = self.projector.to(img_feats.device)

            img_proj = self.projector(img_feats)  # [B, 128, hidden_dim]
            image_tokens = "<im_patch>" * img_proj.size(1)
        else:
            img_proj = None
            image_tokens = ""

        # --- Build text sequences for each attribute ---
        flat_texts, owner, attr_ids = [], [], []

        if not use_text:
            for b in range(B):
                if not use_image_features:
                    raise ValueError("Cannot have both use_text=False and use_image_features=False")
                text = image_tokens + " <SEG>"
                flat_texts.append(text)
                owner.append(b)
                attr_ids.append(-1)
        else:
            if use_fields is None:
                use_fields = self.fields

            for b in range(B):
                case_id = case_name[b]
                if isinstance(case_id, list):
                    case_id = case_id[0] if len(case_id) > 0 else ""

                patient_file = f"{case_id}.txt"
                row = self.attr_df[self.attr_df["Filename"] == patient_file]

                if row.empty:
                    raise ValueError(
                        f"Patient file {patient_file} not found in attributes table."
                    )

                added = False
                for field in use_fields:
                    value = str(row.iloc[0][field])
                    if value == "Unknown":
                        continue

                    if field == "Surgical Margin" and "positive" in value.lower():
                        value = "Positive"

                    seg_tok = self.seg_tokens[field]
                    if use_image_features:
                        text = (
                            image_tokens
                            + f" Clinical finding: {field} is {value}. "
                            + f"Describe Clinical Target Volume (CTV) in one word: {seg_tok}"
                        )
                    flat_texts.append(text)
                    owner.append(b)
                    attr_ids.append(self.fields.index(field))
                    added = True

                if not added:
                    if use_image_features:
                        text = image_tokens + " <SEG>"
                    else:
                        text = "<SEG>"
                    flat_texts.append(text)
                    owner.append(b)
                    attr_ids.append(-1)

        # --- Tokenize ---
        if use_image_features:
            max_len = self.max_length + img_proj.size(1)
        else:
            max_len = self.max_length

        tokens = self.tokenizer(
            flat_texts,
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = tokens["input_ids"].to(device)
        attn_mask = tokens["attention_mask"].to(device)

        # Validate token IDs
        vocab_size = self.token_embedding.weight.size(0)
        max_id = input_ids.max().item()
        if max_id >= vocab_size:
            raise ValueError(f"Token ID {max_id} exceeds vocabulary size {vocab_size}")

        # --- Token embedding ---
        inputs_embeds = self.token_embedding(input_ids)

        # Insert image patch embeddings
        if use_image_features:
            for i in range(len(input_ids)):
                patch_positions = (input_ids[i] == self.im_patch_id).nonzero(as_tuple=True)[0]
                if len(patch_positions) >= img_proj.size(1):
                    patient_idx = owner[i]
                    inputs_embeds[i, patch_positions[:img_proj.size(1)], :] = \
                        img_proj[patient_idx].to(inputs_embeds.dtype)

        # --- Locate <SEG> token positions ---
        seg_pos_list = []
        for i in range(len(input_ids)):
            attr_id = attr_ids[i]
            if attr_id >= 0:
                field = self.fields[attr_id]
                seg_token_id = self.seg_token_ids[field]
            else:
                seg_token_id = self.seg_token_id_original

            seg_positions = (input_ids[i] == seg_token_id).nonzero(as_tuple=True)[0]
            if len(seg_positions) > 0:
                seg_pos = seg_positions[0].item()
            else:
                raise ValueError(
                    f"Cannot find <SEG> token (ID={seg_token_id}) in text {i}: {flat_texts[i]}"
                )
            seg_pos_list.append(seg_pos)

        # --- LLaMA forward ---
        outputs = self.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]  # [B*, L, hidden_dim]

        # Extract <SEG> token features
        seg_idx = torch.tensor(seg_pos_list, device=device, dtype=torch.long)
        out = hidden[torch.arange(hidden.size(0), device=device), seg_idx]  # [B*, hidden_dim]

        # --- Reshape: group by batch sample ---
        num_attrs_per_sample = [owner.count(b) for b in range(B)]
        max_attrs = max(num_attrs_per_sample)

        out_padded = torch.zeros(B, max_attrs, self.hidden_dim, device=out.device, dtype=out.dtype)

        current_idx = 0
        for b in range(B):
            n_attrs = num_attrs_per_sample[b]
            if n_attrs > 0:
                out_padded[b, :n_attrs, :] = out[current_idx:current_idx + n_attrs, :]
                current_idx += n_attrs

        return out_padded  # [B, max_attrs, hidden_dim]
