import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Callable, List, Tuple, Dict
from losses_all import (
    dice_loss_gtvp_gtvn,
    dice_ce_loss_gtvp_gtvn,
    cox_ph_loss,
    mtlr_loss,
    dice_metrics,
)


# -------------------------
# Mask props provider (Option A - precomputed)
# -------------------------
class MaskPropsProvider:
    """
    You precompute props per patient offline.
    This class just fetches them by pid.
    """
    def __init__(self, pid_to_props: dict, props_dim: int):
        self.pid_to_props = pid_to_props
        self.props_dim = props_dim

    def get_batch(self, pids, device) -> torch.Tensor:
        out = []
        for pid in pids:
            v = self.pid_to_props.get(str(pid), None)
            if v is None:
                v = np.zeros(self.props_dim, dtype=np.float32)
            out.append(v)
        return torch.tensor(np.stack(out), dtype=torch.float32, device=device)  # [B,P]


# -------------------------
# Helper to extract spacing/size_x from batch
# -------------------------
def get_spacing_from_batch(batch) -> List[Tuple[float, float, float]]:
    """Extract spacing info from batch dict.
    
    Expects spacing as a tensor of shape [B, 3] from the collated batch.
    """
    if "spacing" in batch:
        spacings = batch["spacing"]
        if isinstance(spacings, torch.Tensor):
            # Shape should be [B, 3] after collation
            if spacings.ndim == 2 and spacings.shape[1] == 3:
                return [tuple(s.tolist()) for s in spacings]
            elif spacings.ndim == 1 and spacings.shape[0] == 3:
                # Single sample case
                return [tuple(spacings.tolist())]
        elif isinstance(spacings, (list, tuple)):
            # Handle list/tuple of tensors or tuples
            result = []
            for s in spacings:
                if isinstance(s, torch.Tensor):
                    result.append(tuple(s.tolist()))
                else:
                    result.append(tuple(s) if len(s) == 3 else (1.0, 1.0, 1.0))
            return result
    # Fallback: assume unit spacing
    B = batch["image"].shape[0]
    return [(1.0, 1.0, 1.0)] * B


def get_sizes_x_from_batch(batch) -> List[int]:
    """Extract size_x info from batch dict.
    
    Expects size_x as a tensor of shape [B] from the collated batch.
    """
    if "size_x" in batch:
        sizes = batch["size_x"]
        if isinstance(sizes, torch.Tensor):
            return sizes.tolist()
        elif isinstance(sizes, (list, tuple)):
            return [int(s) for s in sizes]
        else:
            # Single value
            return [int(sizes)]
    # Fallback: get from image shape
    return [batch["image"].shape[-1]] * batch["image"].shape[0]


# -------------------------
# Train / Eval (multitask)
# -------------------------
def train_one_epoch_multitask(
    seg_model,
    tn_model,
    prog_model,            # Cox or MTLR prognosis model
    loader,
    optimizer,
    tn_criterion,         # your TNMMultiHeadLoss
    tn_metrics_acc, 
    rfs_metrics_acc,      # RFSMetricAccumulator or RFSMetricAccumulatorMTLR
    device,
    scaler=None,
    use_amp=True,
    grad_clip_max_norm=None,
    scheduler=None,
    global_step=0,
    warmup_steps=0,
    base_lr=2e-4,
    lam_seg=1.0,
    lam_tn=1.0,
    lam_cox=1.0,
    mask_props_provider=None,   # optional MaskPropsProvider (precomputed)
    mask_props_extractor=None,  # optional BatchMaskPropsExtractor (on-the-fly from predictions)
    epoch_num=0,                # current epoch number for logging
    uncertainty_loss_module=None,  # optional UncertaintyWeightedLoss (Kendall et al.)
    prog_model_type="cox",      # "cox" or "mtlr"
    mtlr_discretizer=None,      # TimeDiscretizer when prog_model_type="mtlr"
):
    seg_model.train()
    tn_model.train()
    prog_model.train()
    tn_metrics_acc.reset()
    rfs_metrics_acc.reset()

    loss_sums = {
        "loss_total": 0.0,
        "loss_seg": 0.0,
        "loss_tn": 0.0,
        "loss_cox": 0.0,
    }
    seg_metric_sums = {"dice_gtvp": 0.0, "dice_gtvn": 0.0, "dice_mean": 0.0}
    n_batches = 0

    for batch in loader:
        global_step += 1

        # warmup (same pattern you used before) :contentReference[oaicite:2]{index=2}
        if warmup_steps and global_step <= warmup_steps:
            lr_scale = global_step / float(warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * lr_scale

        image = batch["image"].to(device, non_blocking=True)
        seg_gt = batch["seg_gt"].to(device, non_blocking=True).long()

        ehr_num = batch["ehr_num"].to(device, non_blocking=True)
        ehr_cat = batch["ehr_cat"].to(device, non_blocking=True)

        yT = batch["labels"]["T"].to(device, non_blocking=True)
        yN = batch["labels"]["N"].to(device, non_blocking=True)

        rfs_time = batch["labels"]["rfs_time"].to(device, non_blocking=True).float()
        rfs_event = batch["labels"]["rfs_event"].to(device, non_blocking=True).float()

        pids = batch["pid"]

        optimizer.zero_grad(set_to_none=True)

        amp_on = bool(scaler is not None and use_amp and device.startswith("cuda"))

        if amp_on:
            with torch.amp.autocast("cuda"):
                seg_out = seg_model(image)  # returns dict
                seg_logits = seg_out["seg_logits"]  # [B,3,D,H,W]
                deep_feat = seg_out["agg_feat"]     # [B,F]
                
                # Extract mask properties from predictions (on-the-fly)
                mask_props = None
                if mask_props_extractor is not None:
                    spacings = get_spacing_from_batch(batch)
                    sizes_x = get_sizes_x_from_batch(batch)
                    mask_props = mask_props_extractor(seg_logits, spacings, sizes_x, pids)
                elif mask_props_provider is not None:
                    mask_props = mask_props_provider.get_batch(pids, device=device)
                
                # DEBUG: Check for NaN in inputs
                if global_step <= 3:
                    print(f"[DEBUG step={global_step}] deep_feat nan: {torch.isnan(deep_feat).any()}, ehr_num nan: {torch.isnan(ehr_num).any()}")
                    if mask_props is not None:
                        print(f"[DEBUG step={global_step}] mask_props nan: {torch.isnan(mask_props).any()}, mask_props: {mask_props[0]}")
                    print(f"[DEBUG step={global_step}] yT: {yT}, yN: {yN}")
                    print(f"[DEBUG step={global_step}] rfs_time: {rfs_time}, rfs_event: {rfs_event}")
                
                tn_logits = tn_model(deep_feat, ehr_num, ehr_cat, mask_props)
                prog_out = prog_model(deep_feat, ehr_num, ehr_cat, mask_props, tn_logits=tn_logits)

                # DEBUG: Check for NaN in outputs
                if global_step <= 3:
                    print(f"[DEBUG step={global_step}] tn_logits T nan: {torch.isnan(tn_logits['T']).any()}, N nan: {torch.isnan(tn_logits['N']).any()}")
                    print(f"[DEBUG step={global_step}] prog_out nan: {torch.isnan(prog_out).any()}")

                if prog_model_type == "mtlr":
                    idx_durations = torch.from_numpy(
                        mtlr_discretizer.transform(rfs_time.cpu().numpy())
                    ).to(device, non_blocking=True).long()
                    Lcox = mtlr_loss(prog_out, idx_durations, rfs_event)
                else:
                    Lcox = cox_ph_loss(prog_out, rfs_time, rfs_event)

                if uncertainty_loss_module is not None:
                    Lseg, _ = dice_ce_loss_gtvp_gtvn(
                        seg_logits, seg_gt, classes=(1, 2), hard=False
                    )
                    Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
                    L_t = tn_losses["loss_T"]
                    L_n = tn_losses["loss_N"]
                    Ltotal, _ = uncertainty_loss_module(Lseg, L_t, L_n, Lcox)
                else:
                    # dice + CE, identical to the FP32 branch below and to eval_one_epoch_multitask
                    Ldice, _ = dice_loss_gtvp_gtvn(seg_logits, seg_gt, classes=(1, 2), hard=False)
                    Lseg = Ldice + F.cross_entropy(seg_logits, seg_gt)
                    Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
                    Ltotal = lam_seg * Lseg + lam_tn * Ltn + lam_cox * Lcox

                # DEBUG: Check losses
                if global_step <= 3:
                    print(f"[DEBUG step={global_step}] Lseg: {Lseg.item():.4f}, Ltn: {Ltn.item():.4f}, Lcox: {Lcox.item():.4f}")

            scaler.scale(Ltotal).backward()
            if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
                scaler.unscale_(optimizer)
                params = list(seg_model.parameters()) + list(tn_model.parameters()) + list(prog_model.parameters())
                if uncertainty_loss_module is not None:
                    params = params + list(uncertainty_loss_module.parameters())
                torch.nn.utils.clip_grad_norm_(params, grad_clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            seg_out = seg_model(image)  # returns dict
            seg_logits = seg_out["seg_logits"]  # [B,3,D,H,W]
            deep_feat = seg_out["agg_feat"]     # [B,F]
            
            # Extract mask properties from predictions (on-the-fly)
            mask_props = None
            if mask_props_extractor is not None:
                spacings = get_spacing_from_batch(batch)
                sizes_x = get_sizes_x_from_batch(batch)
                mask_props = mask_props_extractor(seg_logits, spacings, sizes_x, pids)
            elif mask_props_provider is not None:
                mask_props = mask_props_provider.get_batch(pids, device=device)
            
            tn_logits = tn_model(deep_feat, ehr_num, ehr_cat, mask_props)
            prog_out = prog_model(deep_feat, ehr_num, ehr_cat, mask_props, tn_logits=tn_logits)

            if prog_model_type == "mtlr":
                idx_durations = torch.from_numpy(
                    mtlr_discretizer.transform(rfs_time.cpu().numpy())
                ).to(device, non_blocking=True).long()
                Lcox = mtlr_loss(prog_out, idx_durations, rfs_event)
            else:
                Lcox = cox_ph_loss(prog_out, rfs_time, rfs_event)

            if uncertainty_loss_module is not None:
                Lseg, _ = dice_ce_loss_gtvp_gtvn(
                    seg_logits, seg_gt, classes=(1, 2), hard=False
                )
                Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
                L_t = tn_losses["loss_T"]
                L_n = tn_losses["loss_N"]
                Ltotal, _ = uncertainty_loss_module(Lseg, L_t, L_n, Lcox)
            else:
                Ldice, _ = dice_loss_gtvp_gtvn(seg_logits, seg_gt, classes=(1, 2), hard=False)
                Lce = F.cross_entropy(seg_logits, seg_gt)
                Lseg = Ldice + Lce
                Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
                Ltotal = lam_seg * Lseg + lam_tn * Ltn + lam_cox * Lcox

            Ltotal.backward()
            if grad_clip_max_norm is not None and grad_clip_max_norm > 0:
                params = list(seg_model.parameters()) + list(tn_model.parameters()) + list(prog_model.parameters())
                if uncertainty_loss_module is not None:
                    params = params + list(uncertainty_loss_module.parameters())
                torch.nn.utils.clip_grad_norm_(params, grad_clip_max_norm)
            optimizer.step()

        # scheduler after optimizer update (same as your code) :contentReference[oaicite:3]{index=3}
        if scheduler is not None and global_step > warmup_steps:
            scheduler.step()

        # metrics
        tn_metrics_acc.update(tn_logits, yT, yN, yM=None, type=None)  # keep your accumulator
        segm = dice_metrics(seg_logits, seg_gt)

        loss_sums["loss_total"] += float(Ltotal.detach().cpu())
        loss_sums["loss_seg"] += float(Lseg.detach().cpu())
        loss_sums["loss_tn"] += float(Ltn.detach().cpu())
        loss_sums["loss_cox"] += float(Lcox.detach().cpu())
        if uncertainty_loss_module is not None:
            for k, v in uncertainty_loss_module.get_sigmas().items():
                loss_sums[f"uncertainty/{k}"] = loss_sums.get(f"uncertainty/{k}", 0.0) + v

        for k in seg_metric_sums:
            seg_metric_sums[k] += segm[k]
        
        rfs_metrics_acc.update(prog_out, rfs_time, rfs_event)

        n_batches += 1

    # average
    for k in loss_sums:
        loss_sums[k] /= max(1, n_batches)
    for k in seg_metric_sums:
        seg_metric_sums[k] /= max(1, n_batches)

    tn_metrics = tn_metrics_acc.compute()
    prog_metrics = rfs_metrics_acc.compute()
    out_metrics = {**seg_metric_sums, **tn_metrics, **prog_metrics}
    return loss_sums, out_metrics, global_step


@torch.no_grad()
def eval_one_epoch_multitask(
    seg_model,
    tn_model,
    prog_model,
    loader,
    tn_criterion,
    tn_metrics_acc,
    rfs_metrics_acc,
    device,
    lam_seg=1.0,
    lam_tn=1.0,
    lam_cox=1.0,
    mask_props_provider=None,
    mask_props_extractor=None,
    uncertainty_loss_module=None,
    prog_model_type="cox",
    mtlr_discretizer=None,
):
    seg_model.eval()
    tn_model.eval()
    prog_model.eval()
    tn_metrics_acc.reset()
    rfs_metrics_acc.reset()

    loss_sums = {
        "loss_total": 0.0,
        "loss_seg": 0.0,
        "loss_tn": 0.0,
        "loss_cox": 0.0,
    }
    seg_metric_sums = {"dice_gtvp": 0.0, "dice_gtvn": 0.0, "dice_mean": 0.0}

    all_risk, all_time, all_event = [], [], []
    n_batches = 0

    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        seg_gt = batch["seg_gt"].to(device, non_blocking=True).long()

        ehr_num = batch["ehr_num"].to(device, non_blocking=True)
        ehr_cat = batch["ehr_cat"].to(device, non_blocking=True)

        yT = batch["labels"]["T"].to(device, non_blocking=True)
        yN = batch["labels"]["N"].to(device, non_blocking=True)

        rfs_time = batch["labels"]["rfs_time"].to(device, non_blocking=True).float()
        rfs_event = batch["labels"]["rfs_event"].to(device, non_blocking=True).float()

        pids = batch["pid"]

        seg_out = seg_model(image)  # returns dict
        seg_logits = seg_out["seg_logits"]  # [B,3,D,H,W]
        deep_feat = seg_out["agg_feat"]     # [B,F]
        
        # Extract mask properties from predictions (on-the-fly)
        mask_props = None
        if mask_props_extractor is not None:
            spacings = get_spacing_from_batch(batch)
            sizes_x = get_sizes_x_from_batch(batch)
            mask_props = mask_props_extractor(seg_logits, spacings, sizes_x, pids)
        elif mask_props_provider is not None:
            mask_props = mask_props_provider.get_batch(pids, device=device)
        
        tn_logits = tn_model(deep_feat, ehr_num, ehr_cat, mask_props)
        prog_out = prog_model(deep_feat, ehr_num, ehr_cat, mask_props, tn_logits=tn_logits)

        if prog_model_type == "mtlr":
            idx_durations = torch.from_numpy(
                mtlr_discretizer.transform(rfs_time.cpu().numpy())
            ).to(device, non_blocking=True).long()
            Lcox = mtlr_loss(prog_out, idx_durations, rfs_event)
        else:
            Lcox = cox_ph_loss(prog_out, rfs_time, rfs_event)

        if uncertainty_loss_module is not None:
            Lseg, _ = dice_ce_loss_gtvp_gtvn(
                seg_logits, seg_gt, classes=(1, 2), hard=False
            )
            Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
            L_t = tn_losses["loss_T"]
            L_n = tn_losses["loss_N"]
            Ltotal, _ = uncertainty_loss_module(Lseg, L_t, L_n, Lcox)
        else:
            Ldice, _ = dice_loss_gtvp_gtvn(seg_logits, seg_gt, classes=(1, 2), hard=False)
            Lce = F.cross_entropy(seg_logits, seg_gt)
            Lseg = Ldice + Lce
            Ltn, tn_losses = tn_criterion(tn_logits, yT, yN)
            Ltotal = lam_seg * Lseg + lam_tn * Ltn + lam_cox * Lcox

        tn_metrics_acc.update(tn_logits, yT, yN, yM=None, type=None)
        segm = dice_metrics(seg_logits, seg_gt)

        loss_sums["loss_total"] += float(Ltotal.detach().cpu())
        loss_sums["loss_seg"] += float(Lseg.detach().cpu())
        loss_sums["loss_tn"] += float(Ltn.detach().cpu())
        loss_sums["loss_cox"] += float(Lcox.detach().cpu())

        for k in seg_metric_sums:
            seg_metric_sums[k] += segm[k]

        rfs_metrics_acc.update(prog_out, rfs_time, rfs_event)

        n_batches += 1

    for k in loss_sums:
        loss_sums[k] /= max(1, n_batches)
    for k in seg_metric_sums:
        seg_metric_sums[k] /= max(1, n_batches)

    tn_metrics = tn_metrics_acc.compute()

    # C-index
    prog_metrics = rfs_metrics_acc.compute()

    # prog_metrics is a dict like {"RFS_cindex": ...}
    cindex = prog_metrics.get("RFS_cindex", float("nan"))
    out_metrics = {**seg_metric_sums, **tn_metrics, "cindex": cindex}
    return loss_sums, out_metrics
