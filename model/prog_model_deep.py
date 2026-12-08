# prognosis_cox_v2_unified_deep.py
# Deeper CoxPH prognosis head to address overfitting issues
# Based on the deep TN model architecture with enhanced capacity

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# -------------------------
# Deeper tabular encoder with multiple residual blocks
# -------------------------
class TabularEncoderDeep(nn.Module):
    """
    Deeper tabular encoder with multiple residual blocks.
    Inputs:
      x_num: [B, num_dim]   (EHR numeric + optional mask_props + optional T/N probs)
      x_cat: [B, F_cat]     (encoded categorical)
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
        emb_drop: float = 0.15,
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
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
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
    zi: [B,img_dim] (U-Net pooled agg_feat)
    zt: [B,tab_dim]
    -> z: [B,fuse_dim]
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
# Deeper CoxPH head (log-risk)
# -------------------------
class CoxPHUnifiedDeep(nn.Module):
    """
    Deeper CoxPH prognosis head with enhanced capacity.
    
    Architecture:
    - EHR + mask_props → TabularEncoderDeep → GatedFusionDeep(image, tabular)
    - TN predictions → short skip projection (1 layer) → concat with fused features
    - [fused + tn_skip] → risk_head → scalar log-risk
    
    The TN skip connection gives Cox loss a SHORT gradient path (~2 layers) back
    to TN logits, instead of routing through ~15 layers of TabularEncoder + GatedFusion.
    This ensures meaningful cross-task gradient flow from prognosis back to staging.

    Inputs:
      agg_feat:   [B, F_agg]     pooled U-Net features
      ehr_num:    [B, F_num]
      ehr_cat:    [B, F_cat]
      mask_props: [B, F_props]   optional side-computed properties
      tn_logits:  dict with "T": [B,4], "N": [B,4] - optional predicted T/N logits
    Output:
      log_risk: [B]
    """
    def __init__(
        self, 
        agg_feat_dim: int,
        ehr_num_dim: int,
        ehr_cat_cardinalities: List[int],
        mask_props_dim: int = 0,
        use_tn_preds: bool = False,  # Whether to use T/N predictions
        num_T: int = 4,              # number of T classes
        num_N: int = 4,              # number of N classes
        tn_skip_dim: int = 64,       # dimension of the TN skip projection
        tab_emb: int = 256,          # Larger than original (192)
        fuse_dim: int = 512,         # Larger than original (384)
        tab_mlp_dim: int = 512,      # Larger than original (384)
        tab_num_blocks: int = 4,     # More residual blocks
        fuse_num_layers: int = 3,    # Deeper fusion
        risk_hidden: int = 512,      # Larger than original (256)
        risk_num_layers: int = 4,    # More layers than original (2)
        drop: float = 0.15,          # Higher dropout for regularization
    ):
        super().__init__()
        self.mask_props_dim = int(mask_props_dim)
        self.use_tn_preds = use_tn_preds
        self.num_T = num_T
        self.num_N = num_N
        self.tn_skip_dim = tn_skip_dim
        
        # Tabular encoder: EHR + mask_props only (TN probs NOT routed through here)
        total_num_dim = ehr_num_dim + self.mask_props_dim

        # Deeper tabular encoder
        self.tab = TabularEncoderDeep(
            num_dim=total_num_dim,
            cat_cardinalities=ehr_cat_cardinalities,
            cat_emb_dim=32,
            out_dim=tab_emb,
            mlp_dim=tab_mlp_dim,
            num_blocks=tab_num_blocks,
            drop=drop,
            emb_drop=0.10,
        )
        
        # Deeper fusion (image + tabular)
        self.fuse = GatedFusionDeep(
            img_dim=agg_feat_dim,
            tab_dim=tab_emb,
            fuse_dim=fuse_dim,
            num_layers=fuse_num_layers,
            drop=drop,
        )

        # --- TN skip connection (SHORT path for cross-task gradient flow) ---
        # Projects T/N softmax probs directly to a small embedding that
        # concatenates with the fused features BEFORE the risk head.
        # Gradient path: Cox loss → risk_head → tn_skip_proj → softmax → TN logits
        # This is only ~2 layers instead of ~15 through the deep encoder + gated fusion.
        if use_tn_preds:
            tn_input_dim = num_T + num_N  # 8 = 4 T-probs + 4 N-probs
            self.tn_skip_proj = nn.Sequential(
                nn.Linear(tn_input_dim, tn_skip_dim),
                nn.LayerNorm(tn_skip_dim),
                nn.GELU(),
                nn.Dropout(drop),
            )
        
        # Risk head input: fuse_dim + (optional) tn_skip_dim
        risk_input_dim = fuse_dim + (tn_skip_dim if use_tn_preds else 0)

        # Deeper risk head (ends in scalar)
        risk_layers = []
        risk_layers.append(nn.Linear(risk_input_dim, risk_hidden))
        risk_layers.append(nn.LayerNorm(risk_hidden))
        risk_layers.append(nn.GELU())
        risk_layers.append(nn.Dropout(0.25))
        
        for _ in range(risk_num_layers - 2):
            risk_layers.append(nn.Linear(risk_hidden, risk_hidden))
            risk_layers.append(nn.LayerNorm(risk_hidden))
            risk_layers.append(nn.GELU())
            risk_layers.append(nn.Dropout(0.20))
        
        risk_layers.append(nn.Linear(risk_hidden, 1))
        self.risk_head = nn.Sequential(*risk_layers)

    def forward(
        self,
        agg_feat: torch.Tensor,
        ehr_num: torch.Tensor,
        ehr_cat: torch.Tensor,
        mask_props: Optional[torch.Tensor] = None,
        tn_logits: Optional[dict] = None,
    ) -> torch.Tensor:
        
        # Start with EHR numeric features
        x_num = ehr_num
        
        # Append mask properties if available
        if self.mask_props_dim > 0:
            if mask_props is None:
                mask_props = torch.zeros(
                    (agg_feat.shape[0], self.mask_props_dim),
                    device=agg_feat.device,
                    dtype=ehr_num.dtype,
                )
            x_num = torch.cat([x_num, mask_props], dim=1)

        # Deep path: tabular encoder + gated fusion (EHR + mask_props + image)
        zt = self.tab(x_num, ehr_cat)      # [B, tab_emb]
        z = self.fuse(agg_feat, zt)         # [B, fuse_dim]
        
        # Short TN skip path: softmax probs → 1-layer projection → concat
        if self.use_tn_preds:
            if tn_logits is not None:
                # Convert logits to probabilities (soft → allows gradient flow)
                t_probs = F.softmax(tn_logits["T"], dim=1)  # [B, num_T]
                n_probs = F.softmax(tn_logits["N"], dim=1)  # [B, num_N]
                tn_feats = torch.cat([t_probs, n_probs], dim=1)  # [B, num_T + num_N]
            else:
                tn_feats = torch.zeros(
                    (agg_feat.shape[0], self.num_T + self.num_N),
                    device=agg_feat.device,
                    dtype=ehr_num.dtype,
                )
            tn_skip = self.tn_skip_proj(tn_feats)  # [B, tn_skip_dim]
            z = torch.cat([z, tn_skip], dim=1)     # [B, fuse_dim + tn_skip_dim]

        log_risk = self.risk_head(z).squeeze(1)  # [B]
        return log_risk
