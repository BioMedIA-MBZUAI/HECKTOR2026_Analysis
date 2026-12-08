"""
Unified Dataset for multi-task learning:
  - Segmentation (CT/PET → GTVp/GTVn)
  - T/N classification
  - RFS prognosis (Cox)

The key insight: mask properties are computed ON-THE-FLY from predicted masks
during training, NOT from the dataset. The dataset only provides:
  - Images (CT, PET)
  - Ground truth segmentation masks (for Dice loss)
  - EHR tabular data
  - Labels (T, N, RFS time, RFS event)
  - Spacing information (for computing mask properties)
"""

from __future__ import annotations
from typing import Dict, Any, Optional, List, Tuple
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import SimpleITK as sitk

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
    ScaleIntensityRanged, NormalizeIntensityd, ResizeWithPadOrCropd,
)


def _load_nnunet_preprocessor(nnunet_model_dir: str):
    """Load nnUNet preprocessor components (PlansManager, ConfigurationManager, DefaultPreprocessor)."""
    from batchgenerators.utilities.file_and_folder_operations import load_json, join
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor

    plans = load_json(join(nnunet_model_dir, "plans.json"))
    dataset_json = load_json(join(nnunet_model_dir, "dataset.json"))
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("3d_fullres")
    preprocessor = DefaultPreprocessor(verbose=False)
    return preprocessor, plans_manager, configuration_manager, dataset_json


def _pad_to_shape(arr: np.ndarray, target_shape: Tuple[int, int, int], constant_value: float = 0) -> np.ndarray:
    """Pad array to target_shape. arr is [C, D, H, W] or [D, H, W]. Pads at the end."""
    if arr.ndim == 4:
        c, d, h, w = arr.shape
        pd, ph, pw = target_shape
        pad_d = max(0, pd - d)
        pad_h = max(0, ph - h)
        pad_w = max(0, pw - w)
        if pad_d == 0 and pad_h == 0 and pad_w == 0:
            return arr
        return np.pad(arr, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=constant_value)
    else:
        d, h, w = arr.shape
        pd, ph, pw = target_shape
        pad_d = max(0, pd - d)
        pad_h = max(0, ph - h)
        pad_w = max(0, pw - w)
        if pad_d == 0 and pad_h == 0 and pad_w == 0:
            return arr
        return np.pad(arr, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=int(constant_value))


def _load_nnunet_intensity_properties(fingerprint_path: str) -> Dict[str, Dict]:
    """Load nnUNet dataset_fingerprint.json intensity properties."""
    with open(fingerprint_path) as f:
        fp = json.load(f)
    return fp.get("foreground_intensity_properties_per_channel", {})


class UnifiedHecktorDataset(Dataset):
    """
    Unified dataset for the multi-task pipeline.
    
    Returns per sample:
        - image: [2, D, H, W] (CT, PET)
        - seg_gt: [D, H, W] (labels: 0=bg, 1=GTVp, 2=GTVn)
        - ehr_num: [F_num] preprocessed numeric EHR features
        - ehr_cat: [F_cat] encoded categorical EHR features
        - labels: dict with T, N, rfs_time, rfs_event
        - spacing: (sx, sy, sz) in mm for computing mask properties
        - size_x: image size in x for laterality computation
        - pid: patient ID
    
    NOTE: Mask properties are NOT included here. They are computed
    from the predicted segmentation during the forward pass.
    """
    
    def __init__(
        self,
        # Tabular data (preprocessed)
        X_num: np.ndarray,       # (N, F_num) float32
        X_cat: np.ndarray,       # (N, F_cat) int64
        yT: np.ndarray,          # (N,) int64
        yN: np.ndarray,          # (N,) int64
        rfs_time: np.ndarray,    # (N,) float32
        rfs_event: np.ndarray,   # (N,) int/float
        pids: List[str],
        # Paths dataframe (CT, PET, mask paths)
        paths_df: pd.DataFrame,
        # Config
        spatial_size: Tuple[int, int, int] = (128, 128, 128),
        ct_col: str = "ct_path",
        pet_col: str = "pet_path",
        mask_col: str = "mask_path",
        id_col: str = "PatientID",
        nnunet_fingerprint_path: Optional[str] = None,
        use_nnunet_preprocessor: bool = False,
        nnunet_model_dir: Optional[str] = None,
    ):
        assert len(X_num) == len(X_cat) == len(yT) == len(yN) == len(pids)
        assert len(rfs_time) == len(rfs_event) == len(pids)
        
        self.use_nnunet_preprocessor = use_nnunet_preprocessor
        self.nnunet_model_dir = nnunet_model_dir
        self._preprocessor = None
        self._plans_manager = None
        self._configuration_manager = None
        self._dataset_json = None

        self.nnunet_intensity = None
        if nnunet_fingerprint_path and os.path.isfile(nnunet_fingerprint_path):
            self.nnunet_intensity = _load_nnunet_intensity_properties(nnunet_fingerprint_path)
        
        self.X_num = X_num.astype(np.float32)
        self.X_cat = X_cat.astype(np.int64)
        self.yT = yT.astype(np.int64)
        self.yN = yN.astype(np.int64)
        self.rfs_time = rfs_time.astype(np.float32)
        self.rfs_event = rfs_event.astype(np.float32)
        self.pids = list(map(str, pids))
        
        self.spatial_size = spatial_size
        
        # Build PID -> path row mapping
        pdf = paths_df.copy()
        pdf[id_col] = pdf[id_col].astype(str)
        pdf = pdf.drop_duplicates(subset=[id_col], keep="first")
        self.pid_to_row = {r[id_col]: r for _, r in pdf.iterrows()}
        
        self.ct_col = ct_col
        self.pet_col = pet_col
        self.mask_col = mask_col
        
        # Check all pids have paths
        missing = [pid for pid in self.pids if pid not in self.pid_to_row]
        if missing:
            raise ValueError(f"{len(missing)} PatientIDs missing from paths_df: {missing[:5]}")
        
        if use_nnunet_preprocessor:
            if not nnunet_model_dir or not os.path.isdir(nnunet_model_dir):
                raise ValueError("use_nnunet_preprocessor=True requires nnunet_model_dir")
            self._preprocessor, self._plans_manager, self._configuration_manager, self._dataset_json = \
                _load_nnunet_preprocessor(nnunet_model_dir)
            # spatial_size is (x,y,z) MONAI order; nnUNet uses (z,y,x). Target for padding = (z,y,x)
            self._nnunet_target_shape = (spatial_size[2], spatial_size[1], spatial_size[0])  # (320, 200, 200)
        
        # MONAI transforms for loading (only when NOT using nnUNet preprocessor)
        if use_nnunet_preprocessor:
            self.img_transform = None
            self.mask_transform = None
        elif self.nnunet_intensity is not None:
            # nnUNet expects raw intensities; we apply nnUNet-style norm in __getitem__
            self.img_transform = Compose([
                LoadImaged(keys=["ct", "pet"]),
                EnsureChannelFirstd(keys=["ct", "pet"]),
                EnsureTyped(keys=["ct", "pet"]),
                ResizeWithPadOrCropd(keys=["ct", "pet"], spatial_size=spatial_size),
            ])
        else:
            self.img_transform = Compose([
                LoadImaged(keys=["ct", "pet"]),
                EnsureChannelFirstd(keys=["ct", "pet"]),
                EnsureTyped(keys=["ct", "pet"]),
                ScaleIntensityRanged(
                    keys=["ct"], a_min=-1024, a_max=1024,
                    b_min=0.0, b_max=1.0, clip=True
                ),
                NormalizeIntensityd(keys=["pet"], nonzero=True, channel_wise=True),
                ResizeWithPadOrCropd(keys=["ct", "pet"], spatial_size=spatial_size),
            ])
        
        self.mask_transform = None if use_nnunet_preprocessor else Compose([
            LoadImaged(keys=["mask"]),
            EnsureChannelFirstd(keys=["mask"]),
            EnsureTyped(keys=["mask"]),
            ResizeWithPadOrCropd(keys=["mask"], spatial_size=spatial_size),
        ])
    
    @property
    def num_dim(self) -> int:
        return self.X_num.shape[1]
    
    @property
    def cat_dim(self) -> int:
        return self.X_cat.shape[1]
    
    def __len__(self) -> int:
        return len(self.pids)
    
    def _get_spacing(self, path: str) -> Tuple[float, float, float]:
        """Get spacing from image file.
        
        Note: Using default spacing to avoid SimpleITK dependency.
        For accurate physical measurements, you may want to read spacing
        from the image metadata using nibabel or store it in paths_df.
        """
        # Default spacing - adjust based on your data
        # HECKTOR typical spacing is around (1.0, 1.0, 2.0) or similar
        return (1.0, 1.0, 1.0)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pid = self.pids[idx]
        row = self.pid_to_row[pid]
        
        ct_path = row[self.ct_col]
        pet_path = row[self.pet_col]
        mask_path = row.get(self.mask_col, None)
        
        # Get spacing from CT (before resizing - needed for mask properties)
        spacing = self._get_spacing(ct_path)
        
        if self.use_nnunet_preprocessor:
            # Use nnUNet's DefaultPreprocessor - exact same pipeline as nnUNet predict
            seg_file = mask_path if (mask_path and os.path.exists(mask_path)) else None
            data, seg, _ = self._preprocessor.run_case(
                [ct_path, pet_path], seg_file,
                self._plans_manager, self._configuration_manager, self._dataset_json
            )
            # data: [2, D, H, W] numpy (z,y,x); seg: [D, H, W] or None
            data = _pad_to_shape(data.astype(np.float32), self._nnunet_target_shape, 0.0)
            image = torch.from_numpy(data).float()
            if seg is not None:
                seg = _pad_to_shape(seg.astype(np.int64), self._nnunet_target_shape, 0)
                if seg.ndim == 4:
                    seg = seg.squeeze(0)  # nnUNet returns [1,D,H,W]; we need [D,H,W]
                seg_gt = torch.from_numpy(seg).long()
            else:
                seg_gt = torch.zeros(self._nnunet_target_shape, dtype=torch.long)
        else:
            # Load and transform images (MONAI path)
            img_d = {"ct": ct_path, "pet": pet_path}
            img_d = self.img_transform(img_d)
            
            ct = img_d["ct"].float()   # [1, D, H, W]
            pet = img_d["pet"].float() # [1, D, H, W]
            
            # nnUNet uses SimpleITK which returns (z,y,x); MONAI/Nibabel returns (x,y,z).
            # Transpose spatial dims (1,2,3) -> (3,2,1) to match nnUNet order.
            if self.nnunet_intensity is not None:
                ct = ct.permute(0, 3, 2, 1)   # [1,x,y,z] -> [1,z,y,x]
                pet = pet.permute(0, 3, 2, 1)
            
            if self.nnunet_intensity is not None:
                # nnUNet-style normalization (CT: clip + mean/std; PET: z-score)
                props0 = self.nnunet_intensity.get("0", {})
                props1 = self.nnunet_intensity.get("1", {})
                if props0:
                    lo, hi = props0.get("percentile_00_5", -1024), props0.get("percentile_99_5", 1024)
                    mean, std = props0.get("mean", 0.0), max(props0.get("std", 1.0), 1e-8)
                    ct = torch.clamp(ct, lo, hi)
                    ct = (ct - mean) / std
                if props1:
                    mean, std = props1.get("mean", 0.0), max(props1.get("std", 1.0), 1e-8)
                    pet = (pet - mean) / std
            
            image = torch.cat([ct, pet], dim=0)  # [2, D, H, W]
            
            # Handle MetaTensor
            if hasattr(image, "as_tensor"):
                image = image.as_tensor()
            image = image.contiguous()
            
            # Load mask
            if mask_path is not None and os.path.exists(mask_path):
                mask_d = {"mask": mask_path}
                mask_d = self.mask_transform(mask_d)
                seg_gt = mask_d["mask"].long().squeeze(0)  # [D, H, W]
                if hasattr(seg_gt, "as_tensor"):
                    seg_gt = seg_gt.as_tensor()
                if self.nnunet_intensity is not None:
                    seg_gt = seg_gt.permute(2, 1, 0)  # [x,y,z] -> [z,y,x]
            else:
                # No GT mask available (e.g., test set) - use zeros
                seg_gt = torch.zeros(self.spatial_size, dtype=torch.long)
                if self.nnunet_intensity is not None:
                    seg_gt = seg_gt.permute(2, 1, 0)  # [x,y,z] -> [z,y,x]
        
        seg_gt = seg_gt.contiguous()
        
        return {
            "image": image,           # [2, D, H, W]
            "seg_gt": seg_gt,         # [D, H, W]
            "ehr_num": torch.from_numpy(self.X_num[idx]),  # [F_num]
            "ehr_cat": torch.from_numpy(self.X_cat[idx]),  # [F_cat]
            "labels": {
                "T": torch.tensor(self.yT[idx], dtype=torch.long),
                "N": torch.tensor(self.yN[idx], dtype=torch.long),
                "rfs_time": torch.tensor(self.rfs_time[idx], dtype=torch.float),
                "rfs_event": torch.tensor(self.rfs_event[idx], dtype=torch.float),
            },
            "spacing": torch.tensor(spacing, dtype=torch.float32),  # [3] - batches to [B, 3]
            "size_x": torch.tensor(self.spatial_size[2], dtype=torch.long),  # scalar -> batches to [B]
            "pid": pid,
        }


def build_unified_datasets(
    df_ehr: pd.DataFrame,
    paths_df: pd.DataFrame,
    preprocessor_config,
    seed: int = 42,
    val_frac: float = 0.15,
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    nnunet_fingerprint_path: Optional[str] = None,
    use_nnunet_preprocessor: bool = False,
    nnunet_model_dir: Optional[str] = None,
    n_folds: Optional[int] = None,
    fold_idx: Optional[int] = None,
    train_pids: Optional[List[str]] = None,
    val_pids: Optional[List[str]] = None,
):
    """
    Build train and validation UnifiedHecktorDataset objects.
    
    Uses EHR-only preprocessing. Mask properties are computed on-the-fly
    from segmentation predictions during training, NOT from precomputed features.
    
    Args:
        df_ehr: EHR dataframe with clinical data and labels (T-stage, N-stage, RFS, Relapse)
        paths_df: DataFrame with ct_path, pet_path, mask_path, PatientID
        preprocessor_config: EHRPreprocessConfig instance
        seed: random seed for splitting
        val_frac: validation fraction (ignored if n_folds is set)
        spatial_size: target spatial size for images
        n_folds: if set, patient-level K-fold CV; fold_idx selects the validation fold
        fold_idx: validation fold in [0, n_folds)
        train_pids: explicit train split patient IDs
        val_pids: explicit val split patient IDs
    
    Returns:
        ds_train, ds_val, preprocessor
    """
    from ehr_prep import prepare_ehr_splits
    
    # Prepare EHR splits (no mask features - those come from on-the-fly extraction)
    bundle = prepare_ehr_splits(
        df_ehr,
        preprocessor_config,
        seed=seed,
        val_frac=val_frac,
        n_folds=n_folds,
        fold_idx=fold_idx,
        train_pids=train_pids,
        val_pids=val_pids,
    )
    
    pre = bundle["preprocessor"]
    
    # Extract arrays (now includes RFS data directly)
    Xn_tr, Xc_tr, yT_tr, yN_tr, rfs_time_tr, rfs_event_tr, pid_tr = bundle["arrays"]["train"]
    Xn_va, Xc_va, yT_va, yN_va, rfs_time_va, rfs_event_va, pid_va = bundle["arrays"]["val"]
    
    # Build datasets
    ds_train = UnifiedHecktorDataset(
        X_num=Xn_tr, X_cat=Xc_tr,
        yT=yT_tr, yN=yN_tr,
        rfs_time=rfs_time_tr, rfs_event=rfs_event_tr,
        pids=pid_tr,
        paths_df=paths_df,
        spatial_size=spatial_size,
        nnunet_fingerprint_path=nnunet_fingerprint_path,
        use_nnunet_preprocessor=use_nnunet_preprocessor,
        nnunet_model_dir=nnunet_model_dir,
    )
    
    ds_val = UnifiedHecktorDataset(
        X_num=Xn_va, X_cat=Xc_va,
        yT=yT_va, yN=yN_va,
        rfs_time=rfs_time_va, rfs_event=rfs_event_va,
        pids=pid_va,
        paths_df=paths_df,
        spatial_size=spatial_size,
        nnunet_fingerprint_path=nnunet_fingerprint_path,
        use_nnunet_preprocessor=use_nnunet_preprocessor,
        nnunet_model_dir=nnunet_model_dir,
    )
    
    return ds_train, ds_val, pre
