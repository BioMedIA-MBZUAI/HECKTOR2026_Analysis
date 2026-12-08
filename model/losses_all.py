from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score, average_precision_score
from lifelines.utils import concordance_index
import torch

# -------------------------
# Class weight utilities
# -------------------------

def class_weights_inverse_freq(y: np.ndarray, n_classes: int, normalize: bool = True) -> torch.Tensor:
    """
    weights[c] ~ 1 / count[c] (with safe handling for missing classes)
    """
    y = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    w = counts.sum() / counts  # inverse freq
    if normalize:
        w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def pos_weight_from_binary(y: np.ndarray) -> torch.Tensor:
    """
    For BCEWithLogitsLoss(pos_weight): pos_weight = N_neg / N_pos
    """
    y = np.asarray(y, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0:
        return torch.tensor(1.0, dtype=torch.float32)
    return torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32)


# -------------------------
# Multi-head loss
# -------------------------

@dataclass
class TNLossConfig:
    # task weights (how much each head contributes to total)
    lamT: float = 1.0
    lamN: float = 1.0
    # lamM: float = 1.0

    # loss types
    use_focal_TN: bool = False   # if True, use focal loss for T/N instead of CE
    focal_gamma: float = 2.0

    # label smoothing (optional, can help)
    label_smoothing_TN: float = 0.0


class FocalCrossEntropy(nn.Module):
    """
    Multiclass focal loss implemented on top of log-softmax.
    Accepts class weights similar to CrossEntropyLoss.
    """
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B,C], target: [B]
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()

        # gather true class
        target = target.long()
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, target.unsqueeze(1)).squeeze(1)

        # optional label smoothing: blend with uniform loss
        if self.label_smoothing > 0:
            C = logits.size(1)
            smooth = -logp.mean(dim=1)  # uniform target
            ce = (1 - self.label_smoothing) * (-logp_t) + self.label_smoothing * smooth
        else:
            ce = -logp_t

        focal = (1 - p_t).pow(self.gamma) * ce

        if self.weight is not None:
            w_t = self.weight.gather(0, target)
            focal = focal * w_t

        return focal.mean()


class TNMMultiHeadLoss(nn.Module):
    """
    Returns:
      loss_total, losses_dict (contains loss_T, loss_N, loss_M, loss_total)
    """
    def __init__(
        self,
        wT: Optional[torch.Tensor] = None,
        
        wN: Optional[torch.Tensor] = None,
        pos_wM: Optional[torch.Tensor] = None,
        cfg: TNLossConfig = TNLossConfig(),
    ):
        super().__init__()
        self.cfg = cfg

        if cfg.use_focal_TN:
            self.loss_T = FocalCrossEntropy(weight=wT, gamma=cfg.focal_gamma)
            self.loss_N = FocalCrossEntropy(weight=wN, gamma=cfg.focal_gamma)
        else:
            self.loss_T = nn.CrossEntropyLoss(weight=wT, label_smoothing=cfg.label_smoothing_TN)
            self.loss_N = nn.CrossEntropyLoss(weight=wN, label_smoothing=cfg.label_smoothing_TN)

        # M is binary (logits shape [B])
        self.loss_M = nn.BCEWithLogitsLoss(pos_weight=pos_wM)

    def forward(
        self,
        logits: Dict[str, torch.Tensor],  # {"T":[B,4], "N":[B,4], "M":[B]}
        yT: torch.Tensor,                 # [B]
        yN: torch.Tensor,                 # [B]
        # yM: torch.Tensor,                 # [B] 0/1
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = logits["T"].device
        n_T_classes = logits["T"].shape[1]
        n_N_classes = logits["N"].shape[1]
        
        # Handle NaN/invalid labels by masking
        # Cast to float first to check for NaN, then check valid range
        yT_f = yT.float()
        yN_f = yN.float()
        valid_T = ~torch.isnan(yT_f) & (yT >= 0) & (yT < n_T_classes)
        valid_N = ~torch.isnan(yN_f) & (yN >= 0) & (yN < n_N_classes)
        
        # Compute losses only on valid samples
        if valid_T.sum() > 0:
            LT = self.loss_T(logits["T"][valid_T], yT[valid_T].long())
        else:
            LT = torch.tensor(0.0, device=device, requires_grad=True)
        
        if valid_N.sum() > 0:
            LN = self.loss_N(logits["N"][valid_N], yN[valid_N].long())
        else:
            LN = torch.tensor(0.0, device=device, requires_grad=True)

        total = self.cfg.lamT * LT + self.cfg.lamN * LN

        losses = {
            "loss_T": LT,  # Keep gradients for uncertainty-weighted loss
            "loss_N": LN,
            # "loss_M": LM.detach(),
            "loss_total": total.detach(),
        }
        return total, losses


# -------------------------
# Metrics accumulator
# -------------------------

def _safe_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


@dataclass
class TNMMetricsConfig:
    # For M head decision threshold
    m_threshold: float = 0.5
    # Whether to compute per-class recall for T/N
    per_class_recall: bool = True


class TNMMetricsAccumulator:
    """
    Collects predictions across batches, then computes metrics once per epoch/split.
    """
    def __init__(self, cfg: TNMMetricsConfig = TNMMetricsConfig()):
        self.cfg = cfg
        self.reset()
    def reset(self) -> None:
        self._yT, self._yN= [], []
        self._pT, self._pN= [], []  # probabilities

    @torch.no_grad()
    def update(self, logits: Dict[str, torch.Tensor], yT: torch.Tensor, yN: torch.Tensor, yM: torch.Tensor, type=None) -> None:

        if type =="ordinal":
                # ----- T/N: ordinal logits [B,3] -> class [B] -----
            # print("im basing it on ordinal")
            predT = corn_predict_class(logits["T"])   # [B] in {0..3}
            predN = corn_predict_class(logits["N"])

            # store as "probabilities" so compute() can keep argmax flow
            pT = _onehot_probs(predT, num_classes=4)  # [B,4]
            pN = _onehot_probs(predN, num_classes=4)
        else:

            pT = torch.softmax(logits["T"], dim=1)
            pN = torch.softmax(logits["N"], dim=1)

        # pM = torch.sigmoid(logits["M"])

        self._yT.append(_safe_numpy(yT))
        self._yN.append(_safe_numpy(yN))
        # self._yM.append(_safe_numpy(yM))

        self._pT.append(_safe_numpy(pT))
        self._pN.append(_safe_numpy(pN))
        # self._pM.append(_safe_numpy(pM))

    def compute(self) -> Dict[str, float]:

        yT = np.concatenate(self._yT).astype(int) if self._yT else np.array([], dtype=int)
        yN = np.concatenate(self._yN).astype(int) if self._yN else np.array([], dtype=int)
        # yM = np.concatenate(self._yM).astype(int) if self._yM else np.array([], dtype=int)

        pT = np.concatenate(self._pT) if self._pT else np.zeros((0, 4), dtype=float)
        pN = np.concatenate(self._pN) if self._pN else np.zeros((0, 4), dtype=float)
        # pM = np.concatenate(self._pM) if self._pM else np.zeros((0,), dtype=float)

        out: Dict[str, float] = {}

        # ---- T ----
        if len(yT) > 0:
            predT = pT.argmax(axis=1)
            out["T_acc"] = float(accuracy_score(yT, predT))
            out["T_balacc"] = float(balanced_accuracy_score(yT, predT))
            out["T_macroF1"] = float(f1_score(yT, predT, average="macro", zero_division=0))
            out["T_weightedF1"] = float(f1_score(yT, predT, average="weighted", zero_division=0))
            if self.cfg.per_class_recall:
                rec = recall_score(yT, predT, average=None, labels=list(range(pT.shape[1])), zero_division=0)
                for i, r in enumerate(rec):
                    out[f"T_recall_c{i}"] = float(r)

        # ---- N ----
        if len(yN) > 0:
            predN = pN.argmax(axis=1)
            out["N_acc"] = float(accuracy_score(yN, predN))
            out["N_balacc"] = float(balanced_accuracy_score(yN, predN))
            out["N_macroF1"] = float(f1_score(yN, predN, average="macro", zero_division=0))
            out["N_weightedF1"] = float(f1_score(yN, predN, average="weighted", zero_division=0))
            if self.cfg.per_class_recall:
                rec = recall_score(yN, predN, average=None, labels=list(range(pN.shape[1])), zero_division=0)
                for i, r in enumerate(rec):
                    out[f"N_recall_c{i}"] = float(r)

        return out


def corn_loss(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    logits: [B, K-1] (raw logits)
    y:      [B] integer labels in {0..K-1}
    """
    assert logits.ndim == 2
    assert logits.size(1) == num_classes - 1

    losses = []
    total_count = 0

    # tasks i = 0..K-2 correspond to "y > i"
    for i in range(num_classes - 1):
        # conditional subset: y > (i-1)  (for i=0 -> all examples)
        mask = (y > (i - 1))
        if mask.sum() == 0:
            continue

        # binary label in this subset: 1 if y > i else 0
        y_i = (y[mask] > i).to(logits.dtype)  # float for math
        pred_i = logits[mask, i]

        # stable BCE using logsigmoid form (paper’s stable variant) :contentReference[oaicite:5]{index=5}
        loss_i = -(F.logsigmoid(pred_i) * y_i +
                   (F.logsigmoid(pred_i) - pred_i) * (1.0 - y_i)).sum()

        losses.append(loss_i)
        total_count += y_i.numel()

    if total_count == 0:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

    # average per-example
    return torch.stack(losses).sum() / total_count

class TNMMultiHeadLossCorn(nn.Module):
    def __init__(self, wT=1.0, wN=1.0, num_T=4, num_N=4):
        super().__init__()
        self.wT, self.wN = wT, wN,
        self.num_T, self.num_N = num_T, num_N
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits_dict, yT, yN, yM):
        # yT,yN: [B] in {0..3}
        loss_T = corn_loss(logits_dict["T"], yT, num_classes=self.num_T)
        loss_N = corn_loss(logits_dict["N"], yN, num_classes=self.num_N)
        # loss_M = self.bce(logits_dict["M"], yM.float())

        loss_total = self.wT * loss_T + self.wN * loss_N 
        parts = {"loss_total": loss_total, "loss_T": loss_T, "loss_N": loss_N}
        return loss_total, parts

def corn_predict_class(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    logits: [B, K-1]
    returns: [B] predicted class in {0..K-1}
    """
    # conditional probs
    p_cond = torch.sigmoid(logits)              # [B, K-1]
    # unconditional P(y > k) via cumulative product
    p_gt = torch.cumprod(p_cond, dim=1)         # [B, K-1]
    # predicted class = number of thresholds passed
    return (p_gt > threshold).sum(dim=1)        # [B]

def _onehot_probs(pred: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    # pred: [B] int
    return F.one_hot(pred, num_classes=num_classes).float()


def dice_loss_binary(p: torch.Tensor, g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    p, g: [B,1,D,H,W]  (soft probs, binary GT)
    """
    inter = (p * g).sum(dim=[1,2,3,4])
    union = p.sum(dim=[1,2,3,4]) + g.sum(dim=[1,2,3,4])
    dice = (2 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()

def segmentation_loss(seg_probs, seg_gt):
    """
    seg_probs: [B,2,D,H,W]
    seg_gt:    [B,1,D,H,W] with labels {0,1,2}
    """
    gtvp_gt = (seg_gt == 1).float()
    gtvn_gt = (seg_gt == 2).float()

    p_gtvp = seg_probs[:, 0:1]
    p_gtvn = seg_probs[:, 1:2]

    loss_p = dice_loss_binary(p_gtvp, gtvp_gt)
    loss_n = dice_loss_binary(p_gtvn, gtvn_gt)

    return loss_p + loss_n, {
        "dice_loss_gtvp": loss_p.detach(),
        "dice_loss_gtvn": loss_n.detach(),
    }


class DiceMetricsAccumulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.inter_p = self.union_p = 0.0
        self.inter_n = self.union_n = 0.0

    @torch.no_grad()
    def update(self, seg_probs, seg_gt):
        gtvp_gt = (seg_gt == 1).float()
        gtvn_gt = (seg_gt == 2).float()

        p_gtvp = seg_probs[:, 0:1]
        p_gtvn = seg_probs[:, 1:2]

        self.inter_p += (p_gtvp * gtvp_gt).sum().item()
        self.union_p += (p_gtvp.sum() + gtvp_gt.sum()).item()

        self.inter_n += (p_gtvn * gtvn_gt).sum().item()
        self.union_n += (p_gtvn.sum() + gtvn_gt.sum()).item()

    def compute(self):
        eps = 1e-6
        return {
            "dice_gtvp": (2*self.inter_p + eps) / (self.union_p + eps),
            "dice_gtvn": (2*self.inter_n + eps) / (self.union_n + eps),
        }


# -------------------------
# MTLR (Multi-Task Logistic Regression) survival loss
# -------------------------
def _mtlr_pad_col(input: torch.Tensor, val: float = 0, where: str = "end") -> torch.Tensor:
    """Add a column of val at start or end of input [B, K]."""
    pad = torch.zeros_like(input[:, :1]) + val
    if where == "end":
        return torch.cat([input, pad], dim=1)
    return torch.cat([pad, input], dim=1)


def _mtlr_cumsum_reverse(phi: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Reverse cumulative sum for MTLR parametrization (pycox utils.cumsum_reverse)."""
    if dim != 1:
        raise NotImplementedError
    phi_padded = _mtlr_pad_col(phi, where="start")
    out = phi.sum(dim=1, keepdim=True) - phi_padded.cumsum(dim=1)
    return out[:, :-1]  # drop last column (zeros)


def mtlr_loss(
    phi: torch.Tensor,
    idx_durations: torch.Tensor,
    events: torch.Tensor,
    reduction: str = "mean",
    epsilon: float = 1e-7,
) -> torch.Tensor:
    """
    Negative log-likelihood for MTLR (Kvamme & Borgan 2019).
    phi: [B, K] raw logits
    idx_durations: [B] int, bin index for each sample (0 to K-1)
    events: [B] 1=event, 0=censored
    """
    if phi.shape[1] <= idx_durations.max():
        return torch.tensor(0.0, device=phi.device, requires_grad=True)
    if events.dtype in (torch.bool, torch.int64, torch.int32):
        events = events.float()
    events = events.view(-1)
    idx_durations = idx_durations.view(-1, 1).long().clamp(0, phi.shape[1] - 1)

    phi = _mtlr_cumsum_reverse(phi, dim=1)
    phi = _mtlr_pad_col(phi)
    gamma = phi.max(dim=1, keepdim=True)[0]
    cumsum = phi.sub(gamma).exp().cumsum(dim=1)
    sum_ = cumsum[:, -1]
    part1 = phi.gather(1, idx_durations).view(-1).sub(gamma.view(-1)).mul(events)
    part2 = -sum_.relu().add(epsilon).log()
    part3 = sum_.sub(cumsum.gather(1, idx_durations).view(-1)).relu().add(epsilon).log().mul(1.0 - events)
    loss = -part1.add(part2).add(part3)
    if reduction == "mean":
        return loss.mean()
    return loss.sum()


def mtlr_phi_to_risk(phi: torch.Tensor, durations: np.ndarray) -> np.ndarray:
    """
    Convert MTLR phi [B, K] to scalar risk [B] for c-index (higher = worse).
    Uses negative expected survival time: risk = -E[T].
    durations: [K+1] bin edges. Bin centers used for E[T].
    """
    phi_np = phi.detach().cpu().numpy()
    phi_t = torch.from_numpy(phi_np)
    phi_t = _mtlr_cumsum_reverse(phi_t, dim=1)
    phi_t = _mtlr_pad_col(phi_t)
    pmf = torch.softmax(phi_t, dim=1)[:, :-1].numpy()  # [B, K]
    durations = np.asarray(durations, dtype=np.float64)
    if len(durations) == pmf.shape[1] + 1:
        centers = 0.5 * (durations[:-1] + durations[1:])
    else:
        centers = durations[: pmf.shape[1]]
    expected_time = (pmf * centers).sum(axis=1)
    return -expected_time  # higher risk = shorter expected survival


class TimeDiscretizer:
    """Discretize survival times into K bins for MTLR. Fitted on training data."""

    def __init__(self, num_durations: int = 32):
        self.num_durations = num_durations
        self.durations_ = None  # [K+1] bin edges

    def fit(self, times: np.ndarray) -> "TimeDiscretizer":
        """Fit bin edges from quantiles of times."""
        times = np.asarray(times, dtype=np.float64)
        times = times[~np.isnan(times)]
        if len(times) < 2:
            self.durations_ = np.linspace(0, np.max(times) + 1, self.num_durations + 1)
            return self
        quantiles = np.linspace(0, 100, self.num_durations + 1)
        self.durations_ = np.percentile(times, quantiles)
        self.durations_[0] = max(0, self.durations_[0] - 1e-6)
        return self

    def transform(self, times: np.ndarray) -> np.ndarray:
        """Return idx_durations [N] in 0..num_durations-1."""
        if self.durations_ is None:
            raise RuntimeError("Call fit() first")
        idx = np.searchsorted(self.durations_[1:], times, side="right")
        return np.clip(idx, 0, self.num_durations - 1).astype(np.int64)


class RFSMetricAccumulatorMTLR:
    """RFS metrics for MTLR: converts phi to risk for c-index."""

    def __init__(self, durations: np.ndarray):
        self.durations = durations
        self.reset()

    def reset(self):
        self._phi = []
        self._time = []
        self._event = []

    @torch.no_grad()
    def update(self, phi: torch.Tensor, time: torch.Tensor, event: torch.Tensor):
        self._phi.append(phi.detach().cpu().numpy())
        self._time.append(time.detach().cpu().numpy())
        self._event.append(event.detach().cpu().numpy())

    def compute(self) -> Dict[str, float]:
        if len(self._phi) == 0:
            return {"RFS_cindex": float("nan")}
        phi = np.concatenate(self._phi)
        time = np.concatenate(self._time)
        event = np.concatenate(self._event)
        valid = ~(np.isnan(phi).any(axis=1) | np.isnan(time) | np.isnan(event))
        if valid.sum() < 2:
            return {"RFS_cindex": float("nan")}
        phi = phi[valid]
        time = time[valid]
        event = event[valid]
        risk = mtlr_phi_to_risk(torch.from_numpy(phi), self.durations)
        try:
            cindex = float(concordance_index(time, -risk, event))
        except Exception:
            cindex = float("nan")
        return {"RFS_cindex": cindex}


def cox_ph_loss(log_risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """
    log_risk: [B]
    time:     [B] float (RFS)
    event:    [B] float/int (Relapse: 1=event, 0=censored)
    """
    # AMP/autocast can push this branch to fp16; force fp32 because
    # logcumsumexp backward is not implemented for Half on some setups.
    log_risk = log_risk.float()
    time = time.float()
    event = event.float()

    # Filter out NaN values
    valid_mask = ~(torch.isnan(log_risk) | torch.isnan(time) | torch.isnan(event))
    if valid_mask.sum() < 2:
        # Not enough valid samples - return zero loss
        return torch.tensor(0.0, device=log_risk.device, requires_grad=True)
    
    log_risk = log_risk[valid_mask]
    time = time[valid_mask]
    event = event[valid_mask].float()
    
    order = torch.argsort(time, descending=True)
    log_risk = log_risk[order]
    event = event[order]

    log_cumsum_exp = torch.logcumsumexp(log_risk, dim=0)
    loss = -torch.sum((log_risk - log_cumsum_exp) * event)

    n_events = torch.clamp(event.sum(), min=1.0)
    return loss / n_events


class RFSMetricAccumulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self._risk = []
        self._time = []
        self._event = []

    @torch.no_grad()
    def update(self, log_risk, time, event):
        self._risk.append(log_risk.detach().cpu().numpy())
        self._time.append(time.detach().cpu().numpy())
        self._event.append(event.detach().cpu().numpy())

    def compute(self):
        if len(self._risk) == 0:
            return {"RFS_cindex": float("nan")}
        risk = np.concatenate(self._risk)
        time = np.concatenate(self._time)
        event = np.concatenate(self._event)
        
        # Filter out NaN values to avoid lifelines error
        valid_mask = ~(np.isnan(risk) | np.isnan(time) | np.isnan(event))
        if valid_mask.sum() < 2:
            return {"RFS_cindex": float("nan")}
        
        risk = risk[valid_mask]
        time = time[valid_mask]
        event = event[valid_mask]
        
        # lifelines expects higher risk = worse outcome → OK
        try:
            cindex = float(concordance_index(time, -risk, event))
        except Exception:
            cindex = float("nan")
        return {"RFS_cindex": cindex}



# -------------------------
# Seg Dice (GTVp + GTVn)
# -------------------------
# def dice_per_class(pred: torch.Tensor, gt: torch.Tensor, cls: int, eps: float = 1e-6) -> torch.Tensor:
#     """
#     pred: [B,D,H,W] binary
#     gt:   [B,D,H,W] binary
#     """
#     pred = pred.float()
#     gt = gt.float()
#     inter = (pred * gt).sum(dim=(1, 2, 3))
#     den = pred.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
#     return (2.0 * inter + eps) / (den + eps)


# def dice_loss_gtvp_gtvn(seg_logits: torch.Tensor, seg_gt: torch.Tensor) -> torch.Tensor:
#     """
#     seg_logits: [B,3,D,H,W]
#     seg_gt:     [B,D,H,W] with {0,1,2}
#     Loss = 1 - mean(dice_gtvp, dice_gtvn) using hard pred (argmax).
#     """
#     pred = seg_logits.argmax(dim=1)  # [B,D,H,W]
#     gtvp_dice = dice_per_class((pred == 1), (seg_gt == 1), cls=1).mean()
#     gtvn_dice = dice_per_class((pred == 2), (seg_gt == 2), cls=2).mean()
#     return 1.0 - 0.5 * (gtvp_dice + gtvn_dice)

import torch
import torch.nn.functional as F

def dice_loss_gtvp_gtvn(
    logits: torch.Tensor,          # [B,3,D,H,W]
    gt: torch.Tensor,              # [B,D,H,W] with {0,1,2}
    classes=(1, 2),
    eps: float = 1e-6,
    hard: bool = False,            # hard=True -> argmax dice (metric), hard=False -> soft dice (loss)
):
    """
    Returns:
      loss: 1 - mean Dice over requested classes
      dice_dict: per-class dice + mean dice
    """
    # --- make prediction maps ---
    if hard:
        pred = logits.argmax(dim=1)  # [B,D,H,W]
        pred_1hot = F.one_hot(pred, num_classes=logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    else:
        pred_1hot = F.softmax(logits, dim=1)  # [B,3,D,H,W] soft probs

    # --- make GT one-hot ---
    num_classes = logits.shape[1]
    gt = gt.clamp(0, num_classes - 1).long()  # guard against invalid labels (e.g. from nnUNet remapping)
    gt_1hot = F.one_hot(gt, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

    dices = {}
    dice_vals = []

    for cls in classes:
        p = pred_1hot[:, cls]  # [B,D,H,W]
        g = gt_1hot[:, cls]    # [B,D,H,W]

        inter = (p * g).sum(dim=(1, 2, 3))
        den = p.sum(dim=(1, 2, 3)) + g.sum(dim=(1, 2, 3))
        dice = (2 * inter + eps) / (den + eps)   # [B]

        dices[f"dice_cls{cls}"] = dice.mean()
        dice_vals.append(dice.mean())

    mean_dice = torch.stack(dice_vals).mean()
    loss = 1.0 - mean_dice

    dices["dice_mean"] = mean_dice
    return loss, dices


def dice_loss_gtvp_gtvn_with_parts(
    logits: torch.Tensor,
    gt: torch.Tensor,
    classes=(1, 2),
    eps: float = 1e-6,
    hard: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """
    Returns per-class dice losses for uncertainty-weighted multi-task learning.

    Returns:
        L_pt: Primary tumor (GTVp) dice loss = 1 - dice_cls1
        L_ln: Lymph node (GTVn) dice loss = 1 - dice_cls2
        L_combined: Mean dice loss (1 - mean_dice)
        dices: Dict with dice_cls1, dice_cls2, dice_mean
    """
    loss, dices = dice_loss_gtvp_gtvn(logits, gt, classes=classes, eps=eps, hard=hard)
    L_pt = 1.0 - dices["dice_cls1"]
    L_ln = 1.0 - dices["dice_cls2"]
    return L_pt, L_ln, loss, dices


def dice_ce_loss_gtvp_gtvn(
    logits: torch.Tensor,
    gt: torch.Tensor,
    classes=(1, 2),
    eps: float = 1e-6,
    hard: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    Segmentation loss as dice + CE (classification-style for uncertainty weighting).

    Returns:
        L_seg: (1 - mean_dice) + cross_entropy
        dices: Dict with dice_cls1, dice_cls2, dice_mean
    """
    Ldice, dices = dice_loss_gtvp_gtvn(logits, gt, classes=classes, eps=eps, hard=hard)
    Lce = F.cross_entropy(logits, gt.clamp(0, logits.shape[1] - 1).long())
    return Ldice + Lce, dices



@torch.no_grad()
def dice_metrics(seg_logits: torch.Tensor, seg_gt: torch.Tensor) -> dict:
    _, dices = dice_loss_gtvp_gtvn(seg_logits, seg_gt, classes=(1, 2), hard=True)
    gtvp = dices["dice_cls1"].item()
    gtvn = dices["dice_cls2"].item()
    return {"dice_gtvp": float(gtvp), "dice_gtvn": float(gtvn), "dice_mean": float(0.5 * (gtvp + gtvn))}




@torch.no_grad()
def harrell_c_index(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """
    Higher risk => earlier event.
    O(N^2) reference implementation (fine for val).
    """
    n = len(time)
    concordant = 0.0
    permissible = 0.0
    ties = 0.0

    for i in range(n):
        if event[i] != 1:
            continue
        for j in range(n):
            if time[j] <= time[i]:
                continue
            permissible += 1
            if risk[i] > risk[j]:
                concordant += 1
            elif risk[i] == risk[j]:
                ties += 1

    if permissible == 0:
        return float("nan")
    return float((concordant + 0.5 * ties) / permissible)

