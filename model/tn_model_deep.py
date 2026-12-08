import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


# -------------------------
# Deeper tabular encoder with multiple residual blocks
# -------------------------
class TabularEncoderDeep(nn.Module):
    """
    Deeper tabular encoder with multiple residual blocks.
    Inputs:
      x_num: [B, num_dim]  (this will be EHR numeric + optional mask_props)
      x_cat: [B, F_cat]
    Output:
      zt: [B, out_dim]
    """
    def __init__(
        self,
        num_dim: int,
        cat_cardinalities: List[int],
        cat_emb_dim: int = 32,  # Slightly larger embeddings
        out_dim: int = 256,     # Larger output dimension
        mlp_dim: int = 512,     # Larger hidden dimension
        num_blocks: int = 4,    # Number of residual blocks
        drop: float = 0.20,     # Slightly higher dropout
        emb_drop: float = 0.2,
    ):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(num_embeddings=int(card), embedding_dim=cat_emb_dim)
            for card in cat_cardinalities
        ])
        self.emb_drop = nn.Dropout(emb_drop)

        emb_total = cat_emb_dim * len(cat_cardinalities)
        in_dim = num_dim + emb_total

        # Initial projection
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.GELU(),
            nn.Dropout(drop * 0.5),  # Lighter dropout on input
        )

        # Residual blocks
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(nn.ModuleDict({
                'fc1': nn.Linear(mlp_dim, mlp_dim),
                'ln1': nn.LayerNorm(mlp_dim),
                'fc2': nn.Linear(mlp_dim, mlp_dim),
                'ln2': nn.LayerNorm(mlp_dim),
                'drop': nn.Dropout(drop),
            }))

        # Output projection
        self.out = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim // 2),
            nn.LayerNorm(mlp_dim // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.75),
            nn.Linear(mlp_dim // 2, out_dim),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        # Embed categorical features
        embs = []
        for i, emb in enumerate(self.embs):
            embs.append(emb(x_cat[:, i]))   # [B,cat_emb_dim]
        e = torch.cat(embs, dim=1) if embs else torch.zeros((x_num.size(0), 0), device=x_num.device)
        e = self.emb_drop(e)

        x = torch.cat([x_num, e], dim=1)
        h = self.input_proj(x)

        # Apply residual blocks
        for block in self.blocks:
            residual = h
            h = block['drop'](F.gelu(block['ln1'](block['fc1'](h))))
            h = block['drop'](F.gelu(block['ln2'](block['fc2'](h))))
            h = h + residual  # Residual connection

        return self.out(h)


# -------------------------
# Enhanced gated fusion with deeper processing
# -------------------------
class GatedFusionDeep(nn.Module):
    """
    Deeper gated fusion with multiple processing layers.
    Inputs:
      zi: [B,img_dim]  (here: U-Net agg_feat)
      zt: [B,tab_dim]
    Output:
      z:  [B,fuse_dim]
    """
    def __init__(self, img_dim: int, tab_dim: int, fuse_dim: int = 512, num_layers: int = 3, drop: float = 0.20):
        super().__init__()
        self.num_layers = num_layers
        
        # Projections
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, fuse_dim),
            nn.LayerNorm(fuse_dim),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, fuse_dim),
            nn.LayerNorm(fuse_dim),
            nn.GELU(),
            nn.Dropout(drop * 0.5),
        )
        
        # Multi-layer gate network
        gate_layers = []
        gate_layers.append(nn.Linear(fuse_dim * 2, fuse_dim))
        gate_layers.append(nn.LayerNorm(fuse_dim))
        gate_layers.append(nn.GELU())
        gate_layers.append(nn.Dropout(drop))
        for _ in range(num_layers - 1):
            gate_layers.append(nn.Linear(fuse_dim, fuse_dim))
            gate_layers.append(nn.LayerNorm(fuse_dim))
            gate_layers.append(nn.GELU())
            gate_layers.append(nn.Dropout(drop))
        gate_layers.append(nn.Linear(fuse_dim, fuse_dim))
        gate_layers.append(nn.Sigmoid())  # gate per-dim
        self.gate = nn.Sequential(*gate_layers)
        
        # Post-processing layers
        post_layers = []
        for i in range(num_layers):
            post_layers.append(nn.Linear(fuse_dim, fuse_dim))
            post_layers.append(nn.LayerNorm(fuse_dim))
            post_layers.append(nn.GELU())
            post_layers.append(nn.Dropout(drop))
        self.post = nn.Sequential(*post_layers)

    def forward(self, zi: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        hi = self.img_proj(zi)
        ht = self.tab_proj(zt)
        g = self.gate(torch.cat([hi, ht], dim=1))  # [B,fuse_dim] in [0,1]
        z = g * hi + (1.0 - g) * ht
        return self.post(z)


# -------------------------
# Deeper task head with more layers
# -------------------------
class MLPHeadDeep(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, num_layers: int = 4, drop: float = 0.25):
        super().__init__()
        layers = []
        
        # First layer
        layers.append(nn.Linear(in_dim, hidden))
        layers.append(nn.LayerNorm(hidden))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(drop))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(drop))
        
        # Output layer
        layers.append(nn.Linear(hidden, out_dim))
        
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -------------------------
# Deeper unified TN head
# -------------------------
class TNHeadUnifiedDeep(nn.Module):
    """
    Deeper TN head for the unified pipeline with enhanced capacity.
    
    Key improvements over the original:
    - Deeper tabular encoder (4 residual blocks vs 2 layers)
    - Larger hidden dimensions (512 vs 384)
    - Deeper fusion network (3 layers vs 1)
    - Deeper classification heads (4 layers vs 2)
    - Higher dropout for better regularization

    Inputs:
      agg_feat:   [B, F_agg]      (from UNet pooled decoder+bottleneck features)
      ehr_num:    [B, F_num]      (preprocessed numeric EHR)
      ehr_cat:    [B, F_cat]      (encoded categorical EHR)
      mask_props: [B, F_props]    (optional side-computed mask properties)

    Outputs:
      dict with:
        "T": [B,4]
        "N": [B,4]
        (optionally "z_fused": [B,fuse_dim])
    """
    def __init__(
        self,
        agg_feat_dim: int,
        ehr_num_dim: int,
        ehr_cat_cardinalities: List[int],
        mask_props_dim: int = 0,
        tab_emb: int = 256,          # Larger than original (192)
        fuse_dim: int = 512,          # Larger than original (384)
        tab_mlp_dim: int = 512,      # Larger than original (384)
        tab_num_blocks: int = 4,     # More residual blocks
        fuse_num_layers: int = 3,     # Deeper fusion
        head_hidden: int = 512,       # Larger than original (256)
        head_num_layers: int = 4,     # More layers than original (2)
        drop: float = 0.20,           # Higher dropout for regularization
        num_T: int = 4,
        num_N: int = 4,
    ):
        super().__init__()
        self.mask_props_dim = int(mask_props_dim)

        # Deeper tabular encoder
        self.tab = TabularEncoderDeep(
            num_dim=ehr_num_dim + self.mask_props_dim,
            cat_cardinalities=ehr_cat_cardinalities,
            cat_emb_dim=32,           # Larger embeddings
            out_dim=tab_emb,
            mlp_dim=tab_mlp_dim,
            num_blocks=tab_num_blocks,
            drop=drop,
            emb_drop=0.15,
        )

        # Deeper fusion
        self.fuse = GatedFusionDeep(
            img_dim=agg_feat_dim,
            tab_dim=tab_emb,
            fuse_dim=fuse_dim,
            num_layers=fuse_num_layers,
            drop=drop,
        )

        # Deeper task heads
        self.head_T = MLPHeadDeep(
            fuse_dim, num_T,
            hidden=head_hidden,
            num_layers=head_num_layers,
            drop=0.15,
        )
        self.head_N = MLPHeadDeep(
            fuse_dim, num_N,
            hidden=head_hidden,
            num_layers=head_num_layers,
            drop=0.15,  
        )

    def forward(
        self,
        agg_feat: torch.Tensor,
        ehr_num: torch.Tensor,
        ehr_cat: torch.Tensor,
        mask_props: Optional[torch.Tensor] = None,
        return_fused: bool = False,
    ) -> Dict[str, torch.Tensor]:

        # Append side mask properties into numeric tabular
        if self.mask_props_dim > 0:
            if mask_props is None:
                mask_props = torch.zeros(
                    (agg_feat.shape[0], self.mask_props_dim),
                    device=agg_feat.device,
                    dtype=ehr_num.dtype,
                )
            x_num = torch.cat([ehr_num, mask_props], dim=1)
        else:
            x_num = ehr_num

        zt = self.tab(x_num, ehr_cat)         # [B,tab_emb]
        z = self.fuse(agg_feat, zt)           # [B,fuse_dim]

        out = {
            "T": self.head_T(z),              # [B,4]
            "N": self.head_N(z),              # [B,4]
        }
        if return_fused:
            out["z_fused"] = z
        return out
