"""
Data loading and mask property extraction helpers for the unified pipeline.
"""

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
    ScaleIntensityRanged, NormalizeIntensityd, ResizeWithPadOrCropd
)
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional

from mask_properties import (
    compute_primary_tumor_features,
    compute_lymph_node_features,
    compute_lymph_node_features_fast,
    TUMOR_LABEL,
    LN_LABEL,
)


def load_ct_pet_fn(spatial_size=(320, 200, 200)):
    """Create a function to load CT/PET images."""
    tx = Compose([
        LoadImaged(keys=["ct", "pet"]),
        EnsureChannelFirstd(keys=["ct", "pet"]),
        EnsureTyped(keys=["ct", "pet"]),
        ScaleIntensityRanged(
            keys=["ct"], a_min=-1024, a_max=1024,
            b_min=0.0, b_max=1.0, clip=True
        ),
        NormalizeIntensityd(
            keys=["pet"], nonzero=True, channel_wise=True
        ),
        ResizeWithPadOrCropd(
            keys=["ct", "pet"], spatial_size=spatial_size
        )
    ])

    def _fn(paths):
        d = {"ct": paths["ct_path"], "pet": paths["pet_path"]}
        d = tx(d)
        x = torch.cat([d["ct"], d["pet"]], dim=0)  # [2, D, H, W]
        return x.contiguous()

    return _fn


from monai.transforms import LoadImage

def load_mask_fn():
    """Create a function to load segmentation masks."""
    loader = LoadImage(image_only=True)

    def _fn(mask_path):
        if mask_path is None:
            return None
        m = loader(mask_path)  # [D,H,W] or [1,D,H,W]
        if m.ndim == 3:
            m = m.unsqueeze(0)
        return m.long().contiguous()

    return _fn


# ============================================================================
# ON-THE-FLY MASK PROPERTY EXTRACTION FROM PREDICTIONS
# ============================================================================

# Define which features to extract and their order
MASK_PROPS_FEATURES = [
    # Primary tumor features
    "tumor_volume_mm3",
    "tumor_max_diameter_3d_mm",
    "tumor_max_diameter_axial_mm",
    # Lymph node features
    "ln_count",
    "ln_total_volume_mm3",
    "ln_max_volume_mm3",
    "ln_max_short_axis_mm",
    "ln_max_long_axis_mm",
    "ln_any_bilateral",
]

MASK_PROPS_DIM = len(MASK_PROPS_FEATURES)


def extract_mask_props_from_logits(
    seg_logits: torch.Tensor,
    spacings: List[Tuple[float, float, float]],
    sizes_x: List[int],
    pids: Optional[List[str]] = None,
    use_softmax: bool = True,
) -> torch.Tensor:
    """
    Extract mask properties from segmentation logits on-the-fly.
    
    This is designed to be called during training/eval after the segmentation
    model produces its output. The properties are computed from the argmax
    predictions (hard labels).
    
    Args:
        seg_logits: [B, 3, D, H, W] - segmentation logits (bg, GTVp, GTVn)
        spacings: List of (sx, sy, sz) tuples for each sample in batch
        sizes_x: List of x-dimension sizes for each sample
        pids: Optional patient IDs (for debugging)
        use_softmax: Whether to apply softmax before argmax
    
    Returns:
        mask_props: [B, MASK_PROPS_DIM] tensor of extracted features
    """
    B = seg_logits.shape[0]
    device = seg_logits.device
    
    # Convert logits to hard predictions
    if use_softmax:
        probs = torch.softmax(seg_logits, dim=1)
    else:
        probs = seg_logits
    
    preds = probs.argmax(dim=1)  # [B, D, H, W]
    
    # Extract features for each sample in batch
    props_list = []
    
    for i in range(B):
        pred_np = preds[i].cpu().numpy()  # [D, H, W] - note: this is (z, y, x)
        spacing = spacings[i] if i < len(spacings) else (1.0, 1.0, 1.0)
        size_x = sizes_x[i] if i < len(sizes_x) else pred_np.shape[2]
        pid = pids[i] if pids and i < len(pids) else f"batch_{i}"
        
        # Create fused array (same format as compute functions expect)
        fused_arr = pred_np.astype(np.uint8)  # Already has 0=bg, 1=GTVp, 2=GTVn
        
        # Compute features
        tumor_feats = compute_primary_tumor_features(
            fused_arr, spacing, size_x, pid
        )
        ln_feats = compute_lymph_node_features_fast(
            fused_arr, spacing, size_x, pid
        )
        
        # Extract the specific features we want in order
        props = []
        for feat_name in MASK_PROPS_FEATURES:
            if feat_name in tumor_feats:
                val = tumor_feats[feat_name]
            elif feat_name in ln_feats:
                val = ln_feats[feat_name]
            else:
                val = 0.0
            
            # Handle NaN
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = 0.0
            props.append(float(val))
        
        props_list.append(props)
    
    # Convert to tensor
    props_tensor = torch.tensor(props_list, dtype=torch.float32, device=device)
    
    # Normalize features to prevent overflow in mixed precision (float16)
    # Features and their indices:
    #   0: tumor_volume_mm3      - log transform (large values ~1e6)
    #   1: tumor_max_diameter_3d_mm - /100 (values ~100-300)
    #   2: tumor_max_diameter_axial_mm - /100 (values ~50-200)
    #   3: ln_count              - log transform (can be large if noisy predictions)
    #   4: ln_total_volume_mm3   - log transform (large values ~1e6)
    #   5: ln_max_volume_mm3     - log transform (large values ~1e6)
    #   6: ln_max_short_axis_mm  - /100 (values ~10-100)
    #   7: ln_max_long_axis_mm   - /100 (values ~10-200)
    #   8: ln_any_bilateral      - no transform (0 or 1)
    
    volume_and_count_indices = [0, 3, 4, 5]  # Use log1p for all large value features
    diameter_indices = [1, 2, 6, 7]
    
    # Log transform for volumes and counts
    for idx in volume_and_count_indices:
        props_tensor[:, idx] = torch.log1p(props_tensor[:, idx])
    
    # Scale diameters by 100 (typical diameters are 10-200mm)
    for idx in diameter_indices:
        props_tensor[:, idx] = props_tensor[:, idx] / 100.0
    
    return props_tensor  # [B, MASK_PROPS_DIM]


def extract_mask_props_differentiable(
    seg_logits: torch.Tensor,
    spacings: List[Tuple[float, float, float]],
) -> torch.Tensor:
    """
    Extract differentiable (soft) mask properties from segmentation logits.
    
    This version uses soft probabilities instead of hard argmax, allowing
    gradients to flow through the mask property computation.
    
    Currently extracts:
        - Soft tumor volume (sum of tumor probability)
        - Soft LN volume (sum of LN probability)
    
    Args:
        seg_logits: [B, 3, D, H, W] - segmentation logits
        spacings: List of (sx, sy, sz) tuples
    
    Returns:
        soft_props: [B, 2] tensor (soft_tumor_vol, soft_ln_vol)
    """
    B = seg_logits.shape[0]
    
    probs = torch.softmax(seg_logits, dim=1)  # [B, 3, D, H, W]
    
    # Probability for each class: p_bg, p_tumor, p_ln
    p_tumor = probs[:, 1]  # [B, D, H, W]
    p_ln = probs[:, 2]     # [B, D, H, W]
    
    # Compute soft volumes (in voxel counts, scale by spacing later if needed)
    soft_tumor_vol = p_tumor.sum(dim=(1, 2, 3))  # [B]
    soft_ln_vol = p_ln.sum(dim=(1, 2, 3))        # [B]
    
    # Scale by voxel volume if spacings provided
    voxel_vols = []
    for spacing in spacings:
        voxel_vols.append(spacing[0] * spacing[1] * spacing[2])
    voxel_vols = torch.tensor(voxel_vols, device=seg_logits.device, dtype=seg_logits.dtype)
    
    soft_tumor_vol = soft_tumor_vol * voxel_vols
    soft_ln_vol = soft_ln_vol * voxel_vols
    
    return torch.stack([soft_tumor_vol, soft_ln_vol], dim=1)  # [B, 2]


class BatchMaskPropsExtractor:
    """
    Helper class to extract mask properties from batches during training.
    
    Usage in training loop:
        extractor = BatchMaskPropsExtractor()
        
        for batch in loader:
            seg_logits, deep_feat = seg_model(image)
            
            # Extract mask props from predictions
            mask_props = extractor(seg_logits, batch["spacing"], batch["size_x"])
            
            # Feed to TN model
            tn_logits = tn_model(deep_feat, ehr_num, ehr_cat, mask_props)
    """
    
    def __init__(self, use_soft: bool = False):
        """
        Args:
            use_soft: If True, use differentiable soft properties (simpler, faster).
                     If False, use full feature extraction (more features, but slower).
        """
        self.use_soft = use_soft
    
    @property
    def props_dim(self) -> int:
        """Return the dimension of the extracted properties."""
        return 2 if self.use_soft else MASK_PROPS_DIM
    
    def __call__(
        self,
        seg_logits: torch.Tensor,
        spacings: List[Tuple[float, float, float]],
        sizes_x: Optional[List[int]] = None,
        pids: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """
        Extract mask properties from segmentation logits.
        
        Args:
            seg_logits: [B, 3, D, H, W]
            spacings: List of (sx, sy, sz) per sample
            sizes_x: List of x sizes (only needed if use_soft=False)
            pids: Optional patient IDs
        
        Returns:
            [B, props_dim] tensor
        """
        if self.use_soft:
            return extract_mask_props_differentiable(seg_logits, spacings)
        else:
            sizes_x_list: List[int]
            if sizes_x is None:
                sizes_x_list = [seg_logits.shape[-1]] * seg_logits.shape[0]
            else:
                sizes_x_list = sizes_x
            return extract_mask_props_from_logits(
                seg_logits, spacings, sizes_x_list, pids, use_softmax=True
            )
