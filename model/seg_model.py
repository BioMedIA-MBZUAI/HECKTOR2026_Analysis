import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


# ----------------------------
# Basic blocks
# ----------------------------
class ConvBlock3D(nn.Module):
    """(Conv -> INorm -> LeakyReLU) x2"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down3D(nn.Module):
    """Downsample then ConvBlock"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.block = ConvBlock3D(out_ch, out_ch)

    def forward(self, x):
        x = self.down(x)
        x = self.block(x)
        return x


class Up3D(nn.Module):
    """Upsample + skip + ConvBlock"""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
        self.block = ConvBlock3D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)

        # handle off-by-1 sizes (common in 3D)
        if x.shape[-3:] != skip.shape[-3:]:
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)

        x = torch.cat([x, skip], dim=1)
        x = self.block(x)
        return x


class GlobalAvgPool3D(nn.Module):
    """[B,C,D,H,W] -> [B,C]"""
    def forward(self, x):
        return x.mean(dim=(2, 3, 4))


# ----------------------------
# UNet with feature returns
# ----------------------------
class UNet3DWithFeatures(nn.Module):
    """
    Input:  x [B,2,D,H,W]  (CT,PET)
    Output:
      - seg_logits [B,out_channels,D,H,W]  (raw logits)
      - seg_probs  [B,out_channels,D,H,W]  (softmax over channels; mutually exclusive)
      - pooled features:
          bottleneck_vec [B,Cb]
          dec_vecs: list of [B,Ci] (from decoder stages)
          all_vec: concatenation [B, sum(Ci)]
    """
    def __init__(self, in_channels: int = 2, base_ch: int = 32, out_channels: int = 2):
        super().__init__()
        self.base_ch = base_ch

        # Encoder
        self.enc0 = ConvBlock3D(in_channels, base_ch)          # skip0
        self.enc1 = Down3D(base_ch, base_ch * 2)               # skip1
        self.enc2 = Down3D(base_ch * 2, base_ch * 4)           # skip2
        self.enc3 = Down3D(base_ch * 4, base_ch * 8)           # skip3

        # Bottleneck
        self.bottleneck = Down3D(base_ch * 8, base_ch * 16)    # bottleneck

        # Decoder
        self.dec3 = Up3D(base_ch * 16, base_ch * 8, base_ch * 8)
        self.dec2 = Up3D(base_ch * 8, base_ch * 4, base_ch * 4)
        self.dec1 = Up3D(base_ch * 4, base_ch * 2, base_ch * 2)
        self.dec0 = Up3D(base_ch * 2, base_ch, base_ch)

        # Segmentation head
        self.out_conv = nn.Conv3d(base_ch, out_channels, kernel_size=1)

        # pooling
        self.gap = GlobalAvgPool3D()
        
        # agg_feat_dim = bottleneck(16C) + dec3(8C) + dec2(4C) + dec1(2C) + dec0(C) = 31C
        self.agg_feat_dim = base_ch * (16 + 8 + 4 + 2 + 1)  # 31 * 32 = 992

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ---- Encoder ----
        s0 = self.enc0(x)      # [B, C,   ...]
        s1 = self.enc1(s0)     # [B, 2C,  ...]
        s2 = self.enc2(s1)     # [B, 4C,  ...]
        s3 = self.enc3(s2)     # [B, 8C,  ...]

        # ---- Bottleneck ----
        b  = self.bottleneck(s3)   # [B,16C,...]

        # ---- Decoder ----
        d3 = self.dec3(b,  s3)     # [B, 8C,...]
        d2 = self.dec2(d3, s2)     # [B, 4C,...]
        d1 = self.dec1(d2, s1)     # [B, 2C,...]
        d0 = self.dec0(d1, s0)     # [B,  C,...]

        seg_logits = self.out_conv(d0)          # [B,out_channels,D,H,W]
        seg_probs  = F.softmax(seg_logits, dim=1)  # mutually exclusive (bg, GTVp, GTVn)

        # ---- pooled features for TN/RFS ----
        bottleneck_vec = self.gap(b)     # [B,16C]
        dec_vecs = [
            self.gap(d3),               # [B, 8C]
            self.gap(d2),               # [B, 4C]
            self.gap(d1),               # [B, 2C]
            self.gap(d0),               # [B,  C]
        ]
        all_vec = torch.cat([bottleneck_vec] + dec_vecs, dim=1)

        return {
            "seg_logits": seg_logits,
            "seg_probs": seg_probs,
            "bottleneck_vec": bottleneck_vec,
            "dec_vecs": dec_vecs,      # list of tensors
            "agg_feat": all_vec,       # [B, feature_dim]
        }

