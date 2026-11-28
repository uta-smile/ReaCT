"""
ReaCT Network: Clinical Text-Guided 3D Medical Image Segmentation.

Architecture:
  - Encoder: 5-level 3D ResidualUnit encoder (MONAI)
  - Text-Image Fusion: M3DTextImageEncoder produces per-attribute features,
    which are projected and fused via TwoWayTransformer at each encoder level.
  - Decoder: 4-level upsampling decoder with skip connections.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import Convolution, ResidualUnit, UpSample

from .text_image_encoder import M3DTextImageEncoder
from .two_way_transformer import TwoWayTransformer


class ReaCTNet(nn.Module):
    """
    ReaCT: Fully integrated UNet with text-image fusion in skip connections.

    Clinical text features (from LLaMA + M3D ViT) are injected at every
    encoder level via bidirectional cross-attention (TwoWayTransformer),
    enabling the segmentation network to leverage patient-specific
    clinical context (e.g., staging, Gleason score).

    Args:
        in_channels: Number of input channels (1 for CT).
        out_channels: Number of output classes (2 for binary segmentation).
        base_channels: Base feature channel count (levels: 1x, 2x, 4x, 8x, 16x).
        fuse_text: Whether to enable text-image fusion.
        use_fields: Clinical fields to use (default: all 6).
        attr_file: Path to patient attributes Excel file.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        base_channels: int = 16,
        fuse_text: bool = True,
        use_fields: Optional[List[str]] = None,
        attr_file: Optional[str] = None,
    ):
        super().__init__()

        self.fuse_text = fuse_text
        self.use_fields = use_fields

        # Channel dimensions at each level: [16, 32, 64, 128, 256]
        self.channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        if self.fuse_text:
            # Text-image encoder (LLaMA + M3D ViT)
            self.text_encoder = M3DTextImageEncoder(attr_file=attr_file)

            # Text-to-visual projectors (4096 -> channel_dim at each level)
            text_dim = 4096
            self.txt2vis = nn.ModuleList([
                nn.Linear(text_dim, self.channels[i]) for i in range(5)
            ])

            # TwoWayTransformer fusion at each encoder level
            self.two_way_transformers = nn.ModuleList([
                TwoWayTransformer(
                    embedding_dim=self.channels[i],
                    num_heads=8,
                    mlp_dim=self.channels[i] * 4,
                ) for i in range(5)
            ])

        # ----- Encoder -----
        self.enc0 = ResidualUnit(
            spatial_dims=3, in_channels=in_channels,
            out_channels=self.channels[0], strides=1, kernel_size=3, subunits=2,
        )
        self.down1 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[0],
            out_channels=self.channels[1], strides=2, kernel_size=3, subunits=2,
        )
        self.down2 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[1],
            out_channels=self.channels[2], strides=2, kernel_size=3, subunits=2,
        )
        self.down3 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[2],
            out_channels=self.channels[3], strides=2, kernel_size=3, subunits=2,
        )
        self.down4 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[3],
            out_channels=self.channels[4], strides=2, kernel_size=3, subunits=2,
        )

        # ----- Decoder -----
        self.up1 = UpSample(
            spatial_dims=3, in_channels=self.channels[4],
            out_channels=self.channels[3], scale_factor=2, mode='nontrainable',
        )
        self.dec1 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[3] * 2,
            out_channels=self.channels[3], strides=1, kernel_size=3, subunits=2,
        )

        self.up2 = UpSample(
            spatial_dims=3, in_channels=self.channels[3],
            out_channels=self.channels[2], scale_factor=2, mode='nontrainable',
        )
        self.dec2 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[2] * 2,
            out_channels=self.channels[2], strides=1, kernel_size=3, subunits=2,
        )

        self.up3 = UpSample(
            spatial_dims=3, in_channels=self.channels[2],
            out_channels=self.channels[1], scale_factor=2, mode='nontrainable',
        )
        self.dec3 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[1] * 2,
            out_channels=self.channels[1], strides=1, kernel_size=3, subunits=2,
        )

        self.up4 = UpSample(
            spatial_dims=3, in_channels=self.channels[1],
            out_channels=self.channels[0], scale_factor=2, mode='nontrainable',
        )
        self.dec4 = ResidualUnit(
            spatial_dims=3, in_channels=self.channels[0] * 2,
            out_channels=self.channels[0], strides=1, kernel_size=3, subunits=2,
        )

        # Final 1x1 convolution
        self.out_conv = Convolution(
            spatial_dims=3, in_channels=self.channels[0],
            out_channels=out_channels, kernel_size=1, strides=1, padding=0,
            conv_only=True,
        )

    def forward(self, x: torch.Tensor, case_name: Optional[List[str]] = None):
        """
        Forward pass with optional text-image fusion.

        Args:
            x: [B, 1, H, W, D] input CT volume patch.
            case_name: List of patient IDs for clinical text lookup.

        Returns:
            logits: [B, out_channels, H, W, D] segmentation logits.
        """
        # ----- Encoder -----
        x0 = self.enc0(x)       # [B, 16,  H,    W,    D   ]
        x1 = self.down1(x0)     # [B, 32,  H/2,  W/2,  D/2 ]
        x2 = self.down2(x1)     # [B, 64,  H/4,  W/4,  D/4 ]
        x3 = self.down3(x2)     # [B, 128, H/8,  W/8,  D/8 ]
        x4 = self.down4(x3)     # [B, 256, H/16, W/16, D/16]

        # ----- Text-Image Fusion -----
        if self.fuse_text and case_name is not None:
            txt_feats = self.text_encoder(case_name, x, use_fields=self.use_fields)
            txt_feats = txt_feats.to(x0.device)

            encoder_feats = [x0, x1, x2, x3, x4]
            fused_feats = []

            for i, enc_feat in enumerate(encoder_feats):
                txt_proj = self.txt2vis[i](txt_feats)  # [B, P, C_i]
                _, fused_feat = self.two_way_transformers[i](
                    image_embedding=enc_feat,
                    image_pe=None,
                    point_embedding=txt_proj,
                )
                fused_feats.append(fused_feat)

            x0, x1, x2, x3, x4 = fused_feats

        # ----- Decoder with skip connections -----
        u3 = self.up1(x4)
        u3 = torch.cat([u3, x3], dim=1)
        u3 = self.dec1(u3)

        u2 = self.up2(u3)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.dec2(u2)

        u1 = self.up3(u2)
        u1 = torch.cat([u1, x1], dim=1)
        u1 = self.dec3(u1)

        u0 = self.up4(u1)
        u0 = torch.cat([u0, x0], dim=1)
        u0 = self.dec4(u0)

        logits = self.out_conv(u0)  # [B, out_channels, H, W, D]

        return logits
