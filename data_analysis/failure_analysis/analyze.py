#!/usr/bin/env python3
"""
Failure analysis, step 2: end-to-end (ours) vs the two top modular teams on the HECKTOR 2026 test set (n = 281).
Reads out/{patients,cases,nodes,pred_nodes}.csv from extract_cases.py. Official metric definitions:
aggregated Dice (GTVp, GTVn), balanced accuracy T (T0 merged into T1) and N, Harrell's C (higher output = longer RFS),
score = 0.25 Dice + 0.35 mean(bal.acc.) + 0.40 C.

  A1  head-to-head: official metrics with 95% bootstrap CIs + paired differences vs ours
  A2  per-patient wins / losses (Dice, T, N with McNemar, per-patient concordance share)
  A3  subgroup forest of paired differences (team - ours)
  B4  staging accuracy vs segmentation quality
  B5  rule-on-predicted-mask decomposition of T / N errors (segmentation-induced vs classifier-induced)
  B6  lesion-level node detection by node size, false-positive nodes
  C7  failure taxonomy: which patients fail for which methods (upset table)
  C8  hard-case predictors (same drivers for both paradigms?)
  C9  risk agreement, KM by predicted tertile, rank-average complementarity

Main comparison: ours (submitted checkpoint) vs team1, team2. ours_ens is secondary; ours_ep057 is post hoc (best
checkpoint ON TEST), reported for reference only.
"""
from __future__ import annotations

import argparse
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index
from scipy.stats import binomtest, spearmanr

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
W_SEG, W_TN, W_C = 0.25, 0.35, 0.40
MAIN = ["ours", "team1", "team2"]
ALL = ["ours", "ours_ens", "ours_ep057", "team1", "team2"]
LABEL = {"ours": "End-to-end (ours)", "ours_ens": "End-to-end ensemble", "ours_ep057": "End-to-end ep057 (post hoc)",
         "team1": "1st place (modular)", "team2": "2nd place (modular)"}
SHORT = {"ours": "Ours", "ours_ens": "Ours-ens", "ours_ep057": "Ours-ep57", "team1": "1st", "team2": "2nd"}
# validated categorical palette (validate_palette.py: all checks pass, all pairs); ensemble = ours hue, hollow marker
COL = {"ours": "#2f6fbf", "ours_ens": "#2f6fbf", "ours_ep057": "#2f6fbf", "team1": "#c9651e", "team2": "#9c3f8f"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e3df"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
})
T_CODE = {"T0": 1, "T1": 1, "T2": 2, "T3": 3, "T4": 4}
N_CODE = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}


# ============================================================================== data
def load(d: Path):
    P = pd.read_csv(d / "patients.csv").set_index("PatientID").sort_index()
    C = pd.read_csv(d / "cases.csv")
    nodes, pnodes = pd.read_csv(d / "nodes.csv"), pd.read_csv(d / "pred_nodes.csv")
    P["T"] = P.T_true.map(T_CODE)
    P["N"] = P.N_true.map(N_CODE)
    M = {}
    for m in ALL:
        c = C[C.method == m].set_index("PatientID").reindex(P.index)
        if c.mask_found.isna().all():
            continue
        c["T"] = c.T_pred.map(T_CODE)
        c["N"] = c.N_pred.map(N_CODE)
        for s in ("GTVp", "GTVn"):
            g = c[f"{s}_gt"]
            c[f"dice_{s}"] = np.where(g > 0, 2 * c[f"{s}_inter"] / (g + c[f"{s}_pred"]).replace(0, np.nan), np.nan)
        M[m] = c
    return P, M, nodes, pnodes


def arrays(P, M):
    """Per-method numpy arrays aligned with P (for fast paired bootstraps)."""
    A = {"time": P.RFS.values, "event": P.Relapse.values.astype(int), "T": P["T"].values, "N": P["N"].values}
    for m, c in M.items():
        A[m] = {k: c[k].values.astype(float) for k in
                ("GTVp_inter", "GTVp_gt", "GTVp_pred", "GTVn_inter", "GTVn_gt", "GTVn_pred", "T", "N", "rfs_pred")}
        for s in ("GTVp", "GTVn"):  # per-case Dice, leaderboard convention
            A[m][f"{s}_dpc"] = dice_per_case(A[m][f"{s}_inter"], A[m][f"{s}_gt"], A[m][f"{s}_pred"])
    return A


def dice_per_case(inter, gt, pred):
    """HECKTOR 2026 leaderboard convention (reproduces the published leaderboard to 4 decimals): per-patient Dice,
    1 if the structure is absent in both GT and prediction, 0 if absent in GT but predicted."""
    den = gt + pred
    return np.where(den > 0, 2 * inter / np.maximum(den, 1), 1.0)


# ============================================================================== metrics
def balacc(y, p):
    cls = np.unique(y)
    return float(np.mean([(p[y == k] == k).mean() for k in cls])) if len(cls) else np.nan


def harrell_c(time, event, pred):
    """Harrell's C, higher pred = longer survival (lifelines convention), O(n^2) vectorised."""
    ti, tj = time[:, None], time[None, :]
    # lifelines rule: i (event) vs j with a later time, or the same time if j is censored
    comp = ((ti < tj) | ((ti == tj) & (event[None, :] == 0))) & (event[:, None] == 1)
    if not comp.any():
        return np.nan
    pi, pj = pred[:, None], pred[None, :]
    conc = (pi < pj) & comp
    ties = (pi == pj) & comp
    return float((conc.sum() + 0.5 * ties.sum()) / comp.sum())


def dice_agg(a, s, idx=None):
    i = slice(None) if idx is None else idx
    den = (a[f"{s}_gt"][i] + a[f"{s}_pred"][i]).sum()
    return 2 * a[f"{s}_inter"][i].sum() / den if den > 0 else np.nan


def official(A, m, idx=None, min_events=0):
    i = np.arange(len(A["time"])) if idx is None else idx
    a = A[m]
    # primary = leaderboard Dice (mean of per-patient Dice over ALL patients); secondary = aggregated Dice
    r = {"dice_p": float(a["GTVp_dpc"][i].mean()), "dice_n": float(a["GTVn_dpc"][i].mean())}
    r["dice"] = (r["dice_p"] + r["dice_n"]) / 2
    r["dice_p_agg"], r["dice_n_agg"] = dice_agg(a, "GTVp", i), dice_agg(a, "GTVn", i)
    r["dice_agg"] = np.nanmean([r["dice_p_agg"], r["dice_n_agg"]])
    r["t_balacc"] = balacc(A["T"][i], a["T"][i])
    r["n_balacc"] = balacc(A["N"][i], a["N"][i])
    r["t_acc"] = float((A["T"][i] == a["T"][i]).mean())
    r["n_acc"] = float((A["N"][i] == a["N"][i]).mean())
    ev = A["event"][i].sum()
    r["c"] = harrell_c(A["time"][i], A["event"][i], a["rfs_pred"][i]) if ev >= max(min_events, 1) else np.nan
    tn = W_TN * (r["t_balacc"] + r["n_balacc"]) / 2 + W_C * r["c"]
    r["score"], r["score_agg"] = W_SEG * r["dice"] + tn, W_SEG * r["dice_agg"] + tn
    return r


METRICS = [("dice_p", "Dice GTVp"), ("dice_n", "Dice GTVn"), ("dice", "Dice mean"), ("t_balacc", "T bal. acc."),
           ("n_balacc", "N bal. acc."), ("c", "C-index"), ("score", "Weighted score"),
           ("dice_agg", "Dice mean (agg.)"), ("score_agg", "Score (agg. Dice)")]
FIG_METRICS = METRICS[:7]


def boot_paired(A, methods, idx_all, n_boot, rng, min_events=0):
    """Paired bootstrap over patients: dict method -> DataFrame (n_boot x metrics)."""
    out = {m: [] for m in methods}
    for _ in range(n_boot):
        b = rng.choice(idx_all, len(idx_all), replace=True)
        for m in methods:
            out[m].append(official(A, m, b, min_events))
    return {m: pd.DataFrame(v) for m, v in out.items()}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) > 20 else (np.nan, np.nan)


def p_boot(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return np.nan
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def fmt(v, lo=None, hi=None, nd=3):
    if v is None or not np.isfinite(v):
        return "n.e."
    s = f"{v:.{nd}f}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


def md_table(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)])


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)


# ============================================================================== A1
def a1(A, methods, n_boot, rng, out, log):
    idx = np.arange(len(A["time"]))
    pt = {m: official(A, m) for m in methods}
    bs = boot_paired(A, methods, idx, n_boot, rng)
    rows = []
    for m in methods:
        r = {"Method": LABEL[m]}
        for k, name in METRICS:
            lo, hi = ci(bs[m][k])
            r[name] = fmt(pt[m][k], lo, hi)
        rows.append(r)
    tab = pd.DataFrame(rows)
    diffs = []
    for m in [x for x in methods if x != "ours"]:
        r = {"Comparison": f"{SHORT[m]} − {SHORT['ours']}"}
        for k, name in METRICS:
            d = bs[m][k] - bs["ours"][k]
            lo, hi = ci(d)
            p = p_boot(d)
            r[name] = fmt(pt[m][k] - pt["ours"][k], lo, hi) + (f" (p={p:.3f})" if np.isfinite(p) else "")
        diffs.append(r)
    dtab = pd.DataFrame(diffs)
    long = pd.DataFrame([dict(method=m, metric=k, value=pt[m][k], lo=ci(bs[m][k])[0], hi=ci(bs[m][k])[1])
                         for m in methods for k, _ in METRICS])
    long.to_csv(out / "A1_metrics.csv", index=False)
    log.append("## A1 Head-to-head (official metrics, 95%% paired bootstrap CI, %d resamples)\n\nDice = leaderboard "
               "definition (mean per-patient Dice over all patients; absent in GT and prediction = 1, false positive on "
               "absent GT = 0; reproduces the published 1st-place Dice 0.6939 and score 0.6403). Aggregated Dice "
               "(2·ΣTP / Σ(GT+pred)) and the score using it are given as secondary columns.\n" % n_boot)
    log.append(md_table(tab) + "\n\nPaired differences (positive = better than ours; two-sided bootstrap p):\n\n"
               + md_table(dtab) + "\n")

    # figure: dot + CI per metric, methods side by side
    fig, axes = plt.subplots(1, len(FIG_METRICS), figsize=(7.2, 1.9), sharey=True)
    for ax, (k, name) in zip(axes, FIG_METRICS):
        for j, m in enumerate(methods):
            sub = long[(long.method == m) & (long.metric == k)].iloc[0]
            hollow = m in ("ours_ens", "ours_ep057")
            ax.errorbar(sub.value, j, xerr=[[sub.value - sub.lo], [sub.hi - sub.value]], fmt="o", ms=4,
                        color=COL[m], mfc="white" if hollow else COL[m], mew=1, elinewidth=0.9, capsize=0, zorder=3)
        ax.set_title(name, fontsize=6.5)
        style(ax)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([SHORT[m] for m in methods])
    axes[0].invert_yaxis()
    save(fig, out, "A1_head_to_head")
    return pt, bs


# ============================================================================== A2
def concordance_share(time, event, pred):
    """Per patient: fraction of comparable pairs involving the patient that the method orders correctly."""
    ti, tj = time[:, None], time[None, :]
    comp = ((ti < tj) | ((ti == tj) & (event[None, :] == 0))) & (event[:, None] == 1)
    np.fill_diagonal(comp, False)
    pi, pj = pred[:, None], pred[None, :]
    good = ((pi < pj) + 0.5 * (pi == pj)) * comp
    num = good.sum(1) + good.sum(0)
    den = comp.sum(1) + comp.sum(0)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def a2(P, M, A, out, log, margin=0.05):
    pp = pd.DataFrame(index=P.index)
    for m in M:
        c = M[m]
        pp[f"dice_p_{m}"], pp[f"dice_n_{m}"] = c.dice_GTVp, c.dice_GTVn
        pp[f"T_ok_{m}"], pp[f"N_ok_{m}"] = (c["T"] == P["T"]).astype(int), (c["N"] == P["N"]).astype(int)
        pp[f"cshare_{m}"] = concordance_share(A["time"], A["event"], A[m]["rfs_pred"])
        pp[f"T_{m}"], pp[f"N_{m}"] = c.T_pred, c.N_pred
    pp = P[["center", "T_true", "N_true", "RFS", "Relapse", "gtvp_ml", "gtvn_ml", "gt_n_nodes"]].join(pp)
    pp.to_csv(out / "A2_per_patient.csv")

    rows = []
    for t in ("team1", "team2"):
        for s, name in (("p", "Dice GTVp"), ("n", "Dice GTVn"), ("cshare", "Concordance share")):
            a = pp[f"dice_{s}_ours"] if s != "cshare" else pp["cshare_ours"]
            b = pp[f"dice_{s}_{t}"] if s != "cshare" else pp[f"cshare_{t}"]
            ok = a.notna() & b.notna()
            d = (b - a)[ok]
            rows.append({"Comparison": f"{SHORT[t]} vs {SHORT['ours']}", "Measure": name, "n": int(ok.sum()),
                         "Team better": int((d > margin).sum()), "Tie (|Δ|≤%.2f)" % margin: int((d.abs() <= margin).sum()),
                         f"{SHORT['ours']} better": int((d < -margin).sum()), "Median Δ (team − ours)": f"{d.median():+.3f}"})
        for s in ("T", "N"):
            a, b = pp[f"{s}_ok_ours"], pp[f"{s}_ok_{t}"]
            only_t, only_o = int(((b == 1) & (a == 0)).sum()), int(((a == 1) & (b == 0)).sum())
            p = binomtest(only_t, only_t + only_o).pvalue if only_t + only_o else np.nan
            rows.append({"Comparison": f"{SHORT[t]} vs {SHORT['ours']}", "Measure": f"{s} stage correct", "n": len(pp),
                         "Team better": only_t, "Tie (|Δ|≤%.2f)" % margin: int((a == b).sum()),
                         f"{SHORT['ours']} better": only_o, "Median Δ (team − ours)": f"McNemar p={p:.3f}"})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "A2_wins.csv", index=False)
    log.append("## A2 Per-patient wins / losses\n\nDice per case (GT present); ties = |Δ| ≤ %.2f. Staging: "
               "discordant pairs (team right & ours wrong vs ours right & team wrong), exact McNemar. Concordance "
               "share = fraction of a patient's comparable pairs ordered correctly. Per-patient table: "
               "`A2_per_patient.csv` (use it to pick the qualitative cases).\n\n" % margin + md_table(tab) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(4.4, 4.3))
    for i, s in enumerate(("p", "n")):
        for j, t in enumerate(("team1", "team2")):
            ax = axes[i, j]
            a, b = pp[f"dice_{s}_ours"], pp[f"dice_{s}_{t}"]
            ok = a.notna() & b.notna()
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls="--", zorder=1)
            ax.fill_between([0, 1], [-margin, 1 - margin], [margin, 1 + margin], color=GRID, lw=0, zorder=0)
            ax.scatter(a[ok], b[ok], s=7, color=COL[t], alpha=0.75, lw=0.3, edgecolor="white", zorder=2)
            d = (b - a)[ok]
            ax.text(0.03, 0.97, f"{SHORT[t]} better: {(d > margin).sum()}", transform=ax.transAxes, va="top", fontsize=6)
            ax.text(0.97, 0.03, f"{SHORT['ours']} better: {(d < -margin).sum()}", transform=ax.transAxes, ha="right", fontsize=6)
            ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
            ax.set_xlabel(f"{SHORT['ours']} · Dice {'GTVp' if s == 'p' else 'GTVn'}")
            ax.set_ylabel(f"{SHORT[t]} · Dice {'GTVp' if s == 'p' else 'GTVn'}")
            style(ax, None)
    fig.tight_layout()
    save(fig, out, "A2_per_patient_dice")
    return pp


# ============================================================================== A3
def a3(P, A, out, log, n_boot, rng, min_events):
    gp = P.gtvp_ml.where(P.gtvp_ml > 0)
    gn = P.gtvn_ml.where(P.gtvn_ml > 0)
    qp, qn = gp.quantile([1 / 3, 2 / 3]).values, gn.quantile([1 / 3, 2 / 3]).values
    F = pd.DataFrame(index=P.index)
    F["Center"] = P.center
    F["HPV"] = P["HPV Status"].map({1.0: "Positive", 0.0: "Negative"}).fillna("Unknown")
    F["GTVp volume"] = np.select([P.gtvp_ml == 0, P.gtvp_ml <= qp[0], P.gtvp_ml <= qp[1]], ["None", "Small", "Medium"], "Large")
    F["GTVn volume"] = np.select([P.gtvn_ml == 0, P.gtvn_ml <= qn[0], P.gtvn_ml <= qn[1]], ["No nodes", "Small", "Medium"], "Large")
    F["T stage"] = P.T_true.replace({"T0": "T1"}).map(lambda x: x.replace("T1", "T0–1"))
    F["N stage"] = P.N_true
    order = {"Center": ["CHUB", "USZ", "CHUN"], "HPV": ["Positive", "Negative", "Unknown"],
             "GTVp volume": ["Small", "Medium", "Large"], "GTVn volume": ["No nodes", "Small", "Medium", "Large"],
             "T stage": ["T0–1", "T2", "T3", "T4"], "N stage": ["N0", "N1", "N2", "N3"]}
    mets = [("dice_p", "Dice GTVp"), ("dice_n", "Dice GTVn"), ("t_acc", "T accuracy"), ("n_acc", "N accuracy"), ("c", "C-index")]
    rows = []
    groups = [("Overall", "All", np.arange(len(P)))] + [
        (f, l, np.where(F[f].values == l)[0]) for f, lv in order.items() for l in lv]
    for fac, lev, idx in groups:
        if len(idx) < 5:
            continue
        pt = {m: official(A, m, idx, min_events) for m in MAIN}
        bs = boot_paired(A, MAIN, idx, n_boot, rng, min_events)
        r = dict(factor=fac, level=lev, n=len(idx), events=int(A["event"][idx].sum()))
        for k, _ in mets:
            for m in MAIN:
                r[f"{k}_{m}"] = pt[m][k]
            for t in ("team1", "team2"):
                d = bs[t][k] - bs["ours"][k]
                r[f"{k}_d_{t}"] = pt[t][k] - pt["ours"][k]
                r[f"{k}_d_{t}_lo"], r[f"{k}_d_{t}_hi"] = ci(d)
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "A3_subgroups.csv", index=False)
    tab = R[["factor", "level", "n", "events"]].copy()
    for k, name in mets:
        tab[name + " " + SHORT["ours"]] = R[f"{k}_ours"].map(lambda v: fmt(v))
        for t in ("team1", "team2"):
            tab[f"{name} Δ{SHORT[t]}"] = [fmt(a, b, c, 2) for a, b, c in
                                         zip(R[f"{k}_d_{t}"], R[f"{k}_d_{t}_lo"], R[f"{k}_d_{t}_hi"])]
    log.append("## A3 Subgroups: paired differences team − ours (95%% bootstrap CI, %d resamples; positive = team "
               "better). Dice = leaderboard definition (per-patient mean; in the node-free subgroup, GTVn Dice = share of "
               "patients with no false-positive node). Accuracy (not balanced) within subgroups; C-index only with "
               "≥ %d events.\n\n"
               % (n_boot, min_events) + md_table(tab) + "\n")

    # forest
    fig, axes = plt.subplots(1, len(mets), figsize=(7.2, 0.16 * len(R) + 0.8), sharey=True)
    ylab = [f"{l}  (n={n})" if f != "Overall" else f"Overall (n={n})" for f, l, n in zip(R.factor, R.level, R.n)]
    y = np.arange(len(R))
    for ax, (k, name) in zip(axes, mets):
        ax.axvline(0, color=MUTED, lw=0.6)
        for off, t in ((-0.17, "team1"), (0.17, "team2")):
            v, lo, hi = R[f"{k}_d_{t}"], R[f"{k}_d_{t}_lo"], R[f"{k}_d_{t}_hi"]
            ok = np.isfinite(v)
            ax.errorbar(v[ok], y[ok] + off, xerr=[(v - lo)[ok], (hi - v)[ok]], fmt="o", ms=2.6, color=COL[t],
                        elinewidth=0.7, capsize=0, label=SHORT[t] + " − " + SHORT["ours"], zorder=3)
        ax.set_title(f"Δ {name}", fontsize=6.5)
        style(ax)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, symmetric=True))
        # factor separators
        for i in range(1, len(R)):
            if R.factor.iloc[i] != R.factor.iloc[i - 1]:
                ax.axhline(i - 0.5, color=GRID, lw=0.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ylab, fontsize=5.5)
    axes[0].invert_yaxis()
    for i in range(len(R)):
        if i == 0 or R.factor.iloc[i] != R.factor.iloc[i - 1]:
            if R.factor.iloc[i] != "Overall":
                axes[0].annotate(R.factor.iloc[i], xy=(0, i), xycoords=("axes fraction", "data"), xytext=(-78, 0),
                                 textcoords="offset points", fontsize=5.5, fontweight="bold", va="center", ha="right")
    axes[-1].legend(loc="lower right", fontsize=5.5, bbox_to_anchor=(1, 1.04), ncol=2)
    save(fig, out, "A3_subgroup_differences")


# ============================================================================== B4
def b4(P, M, out, log):
    bins_p = [0, 0.5, 0.7, 0.8, 1.0001]
    lab_p = ["<0.5", "0.5–0.7", "0.7–0.8", "≥0.8"]
    rows = []
    for m in MAIN:
        c = M[m]
        tok = (c["T"] == P["T"])
        nok = (c["N"] == P["N"])
        b = pd.cut(c.dice_GTVp, bins_p, labels=lab_p, right=False)
        for l in lab_p:
            s = b == l
            rows.append(dict(method=m, stage="T", bin=f"GTVp Dice {l}", n=int(s.sum()), acc=tok[s].mean()))
        # N: node patients by GTVn Dice; N0 patients by whether any node was predicted
        has = P.gtvn_ml > 0
        bn = pd.cut(c.dice_GTVn.where(has), bins_p, labels=lab_p, right=False)
        for l in lab_p:
            s = bn == l
            rows.append(dict(method=m, stage="N", bin=f"GTVn Dice {l}", n=int(s.sum()), acc=nok[s].mean()))
        for l, s in (("N0, no node predicted", (~has) & (c.GTVn_pred == 0)), ("N0, node(s) predicted", (~has) & (c.GTVn_pred > 0))):
            rows.append(dict(method=m, stage="N", bin=l, n=int(s.sum()), acc=nok[s].mean()))
        # logistic slope: odds of correct staging per +0.1 Dice
        for stage, ok, d in (("T", tok, c.dice_GTVp), ("N", nok, c.dice_GTVn.where(has))):
            z = pd.DataFrame({"y": ok.astype(int), "x": d * 10}).dropna()
            try:
                f = sm.Logit(z.y, sm.add_constant(z.x)).fit(disp=0)
                orr, (lo, hi) = np.exp(f.params.x), np.exp(f.conf_int().loc["x"].values)
                rows.append(dict(method=m, stage=stage, bin="OR per +0.1 Dice", n=len(z), acc=np.nan,
                                 OR=orr, OR_lo=lo, OR_hi=hi, p=f.pvalues.x))
            except Exception:  # noqa: BLE001
                pass
    R = pd.DataFrame(rows)
    R.to_csv(out / "B4_staging_vs_seg.csv", index=False)
    tab = R[R.bin != "OR per +0.1 Dice"].pivot_table(index=["stage", "bin"], columns="method", values=["acc", "n"], sort=False)
    show = pd.DataFrame({"Stage": [i[0] for i in tab.index], "Segmentation quality": [i[1] for i in tab.index]})
    for m in MAIN:
        show[SHORT[m]] = [f"{a:.2f} (n={int(n)})" if np.isfinite(a) else f"– (n={int(n)})"
                          for a, n in zip(tab[("acc", m)], tab[("n", m)])]
    orr = R[R.bin == "OR per +0.1 Dice"]
    log.append("## B4 Staging accuracy vs segmentation quality\n\n" + md_table(show) +
               "\n\nLogistic regression, odds of a correct stage per +0.1 per-case Dice:\n\n" + md_table(pd.DataFrame({
                   "Method": orr.method.map(SHORT), "Stage": orr.stage,
                   "OR [95% CI]": [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(orr.OR, orr.OR_lo, orr.OR_hi)],
                   "p": orr.p.map(lambda v: f"{v:.3f}"), "n": orr.n})) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.9), gridspec_kw={"width_ratios": [4, 6]})
    for ax, stage in zip(axes, ("T", "N")):
        sub = R[(R.stage == stage) & (R.bin != "OR per +0.1 Dice")]
        cats = list(dict.fromkeys(sub.bin))
        x = np.arange(len(cats))
        w = 0.26
        for j, m in enumerate(MAIN):
            s = sub[sub.method == m].set_index("bin").reindex(cats)
            ax.bar(x + (j - 1) * w, s.acc, w * 0.92, color=COL[m], label=SHORT[m], zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("GTVp Dice ", "").replace("GTVn Dice ", "").replace(", ", "\n") for c in cats], fontsize=5.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{stage}-stage accuracy")
        ax.set_xlabel("per-case GTVp Dice" if stage == "T" else "per-case GTVn Dice  |  node-negative patients")
        style(ax, "y")
    axes[1].legend(fontsize=5.5, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    fig.tight_layout()
    save(fig, out, "B4_staging_vs_seg")


# ============================================================================== B5
def b5(P, M, out, log):
    rows, summ = [], []
    for m in MAIN:
        c = M[m]
        for stage in ("T", "N"):
            ok = c[stage] == P[stage]
            if stage == "T":
                rule_ok = c.pred_T_size == P.gt_T_size
                t34 = P["T"].isin([3, 4]) & c["T"].isin([3, 4]) & ~ok
            else:
                rule_ok = c.pred_N_rule == P.gt_N_rule
                t34 = pd.Series(False, index=P.index)
            cat = np.select(
                [ok & rule_ok, ok & ~rule_ok, ~ok & t34, ~ok & rule_ok, ~ok & ~rule_ok],
                ["Correct", "Correct despite mask", "T3↔T4 (not decidable from size)",
                 "Classifier error (mask adequate)", "Segmentation-induced"], "?")
            vc = pd.Series(cat).value_counts()
            for k, v in vc.items():
                rows.append(dict(method=m, stage=stage, category=k, n=int(v), pct=100 * v / len(P)))
        # what if the published N rule were applied to the method's own mask?
        rule_n = c.pred_N_rule.map(N_CODE)
        okr = rule_n.notna()
        summ.append(dict(Method=SHORT[m],
                         **{"N bal. acc. (own classifier)": f"{balacc(P.N.values, c.N.values):.3f}",
                            "N bal. acc. (rule on own mask)": f"{balacc(P.N.values[okr], rule_n.values[okr].astype(float)):.3f}",
                            "N classifier = rule on own mask": f"{(c.N_pred == c.pred_N_rule).mean():.2f}",
                            "T size group: own mask = GT mask": f"{(c.pred_T_size == P.gt_T_size).mean():.2f}",
                            "N rule: own mask = GT mask": f"{(c.pred_N_rule == P.gt_N_rule).mean():.2f}"}))
    R = pd.DataFrame(rows)
    R.to_csv(out / "B5_error_decomposition.csv", index=False)
    piv = R.pivot_table(index=["stage", "category"], columns="method", values="n", fill_value=0).reindex(columns=MAIN)
    show = pd.DataFrame({"Stage": [i[0] for i in piv.index], "Category": [i[1] for i in piv.index],
                         **{SHORT[m]: [f"{int(v)} ({100 * v / len(P):.0f}%)" for v in piv[m]] for m in MAIN}})
    log.append("## B5 Rule-on-predicted-mask decomposition\n\nThe official T/N labels were produced by rules applied to "
               "the GT mask (T: size group T0/T1/T2/'T3 or T4' from the GTVp max 3D diameter; N: AJCC-7 rule on GTVn "
               "connected components). Applying the same rules to each method's OWN predicted mask splits wrong stages "
               "into *segmentation-induced* (the predicted mask itself implies a different stage than the GT mask) and "
               "*classifier errors* (the mask implies the right stage but the T/N output is wrong).\n\n"
               + md_table(show) + "\n\n" + md_table(pd.DataFrame(summ)) + "\n")

    cats = ["Correct", "Correct despite mask", "T3↔T4 (not decidable from size)", "Classifier error (mask adequate)",
            "Segmentation-induced"]
    shades = {"Correct": "#d9d8d3", "Correct despite mask": "#ecebe7", "T3↔T4 (not decidable from size)": "#b9b7b0",
              "Classifier error (mask adequate)": "#5b5a56", "Segmentation-induced": "#1f1f1e"}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 1.5), sharey=True)
    for ax, stage in zip(axes, ("T", "N")):
        for j, m in enumerate(MAIN):
            left = 0
            for k in cats:
                v = R[(R.method == m) & (R.stage == stage) & (R.category == k)].pct.sum()
                if v == 0:
                    continue
                ax.barh(j, v, left=left, color=shades[k], edgecolor="white", lw=0.8, height=0.62,
                        label=k if (j == 0 and stage == "T") or (k == "Segmentation-induced" and j == 0) else None)
                if v >= 7:
                    ax.text(left + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if k in ("Classifier error (mask adequate)", "Segmentation-induced") else INK)
                left += v
        ax.set_title(f"{stage} stage", fontsize=6.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of patients")
        style(ax, None)
    axes[0].set_yticks(range(len(MAIN)))
    axes[0].set_yticklabels([SHORT[m] for m in MAIN])
    axes[0].invert_yaxis()
    h, l = [], []
    for ax in axes:
        hh, ll = ax.get_legend_handles_labels()
        for a, b in zip(hh, ll):
            if b not in l:
                h.append(a); l.append(b)
    order = [l.index(k) for k in cats if k in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], ncol=3, fontsize=5.5, loc="upper center",
               bbox_to_anchor=(0.5, 1.22))
    save(fig, out, "B5_error_decomposition")


# ============================================================================== B6
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def b6(P, nodes, pnodes, out, log):
    bins = [-np.inf, 10, 20, 30, np.inf]
    labs = ["<10 mm", "10–20 mm", "20–30 mm", ">30 mm"]
    nodes = nodes.copy()
    nodes["size"] = pd.cut(nodes.long_axis_mm.fillna(0), bins, labels=labs)
    rows = []
    for m in MAIN:
        nd = nodes[nodes.method == m]
        for l in labs + ["All"]:
            s = nd if l == "All" else nd[nd["size"] == l]
            k, n = int(s.detected.sum()), len(s)
            lo, hi = wilson(k, n)
            rows.append(dict(method=m, size=l, n_nodes=n, detected=k, sensitivity=k / n if n else np.nan, lo=lo, hi=hi,
                             as_primary=int((s.labelled_primary > 0).sum())))
    S = pd.DataFrame(rows)
    fp = []
    for m in MAIN:
        pn = pnodes[pnodes.method == m]
        f = pn[~pn.true_positive]
        n0 = P.index[P.gtvn_ml == 0]
        fp.append(dict(method=m, fp_per_patient=len(f) / len(P),
                       fp10_per_patient=(f.long_axis_mm >= 10).sum() / len(P),
                       fp_on_primary=int(f.on_gt_primary.sum()),
                       fp_volume_ml_median=f.volume_ml.median() if len(f) else np.nan,
                       n0_with_fp=int(f[f.PatientID.isin(n0)].PatientID.nunique()), n0=len(n0)))
    FP = pd.DataFrame(fp)
    S.to_csv(out / "B6_node_sensitivity.csv", index=False)
    FP.to_csv(out / "B6_false_positive_nodes.csv", index=False)
    show = S.pivot_table(index="size", columns="method", values="sensitivity", sort=False).reindex(labs + ["All"])
    nn = S[S.method == "ours"].set_index("size").n_nodes
    t1 = pd.DataFrame({"GT node long axis": show.index, "n nodes": [int(nn[i]) for i in show.index],
                       **{SHORT[m]: [f"{v:.2f}" for v in show[m]] for m in MAIN}})
    t2 = pd.DataFrame({"Method": FP.method.map(SHORT), "FP components / patient": FP.fp_per_patient.map("{:.2f}".format),
                       "FP ≥10 mm / patient": FP.fp10_per_patient.map("{:.2f}".format),
                       "FP touching GT primary": FP.fp_on_primary,
                       "N0 patients with ≥1 FP node": [f"{a}/{b}" for a, b in zip(FP.n0_with_fp, FP.n0)]})
    log.append("## B6 Lesion-level node detection\n\nGT nodes = 6-connected GTVn components (as in the N rule); detected = "
               "overlaps any predicted GTVn voxel. FP = predicted GTVn component touching no GT node.\n\n"
               + md_table(t1) + "\n\n" + md_table(t2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.9), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    x = np.arange(len(labs))
    for j, m in enumerate(MAIN):
        s = S[(S.method == m) & (S["size"].isin(labs))].set_index("size").reindex(labs)
        ax.errorbar(x + (j - 1) * 0.12, s.sensitivity, yerr=[s.sensitivity - s.lo, s.hi - s.sensitivity], fmt="-o",
                    ms=3.5, lw=1.2, color=COL[m], elinewidth=0.7, capsize=0, label=SHORT[m])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={int(nn[l])})" for l in labs], fontsize=5.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Node detection sensitivity")
    ax.set_xlabel("GT node long axis")
    ax.legend(fontsize=5.5, loc="lower right")
    style(ax, "y")
    ax = axes[1]
    for j, m in enumerate(MAIN):
        r = FP[FP.method == m].iloc[0]
        ax.bar(j, r.fp_per_patient, 0.6, color=COL[m], alpha=0.35, zorder=2)
        ax.bar(j, r.fp10_per_patient, 0.6, color=COL[m], zorder=3)
    ax.set_xticks(range(len(MAIN)))
    ax.set_xticklabels([SHORT[m] for m in MAIN])
    ax.set_ylabel("False-positive nodes / patient")
    ax.text(0.98, 0.98, "light: all\ndark: ≥10 mm", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=MUTED)
    style(ax, "y")
    fig.tight_layout()
    save(fig, out, "B6_node_detection")


# ============================================================================== C7
def failure_flags(P, M, nodes, pnodes):
    F = {}
    for m in MAIN:
        c = M[m]
        nd = nodes[(nodes.method == m) & (nodes.long_axis_mm >= 10) & (~nodes.detected)]
        pn = pnodes[(pnodes.method == m) & (~pnodes.true_positive) & (pnodes.long_axis_mm >= 10)]
        top = c.rfs_pred >= c.rfs_pred.quantile(2 / 3)
        F[m] = pd.DataFrame({
            "GTVp Dice < 0.5": (c.dice_GTVp < 0.5) & P.gtvp_ml.gt(0),
            "Missed node ≥10 mm": P.index.isin(nd.PatientID),
            "False node ≥10 mm": P.index.isin(pn.PatientID),
            "T stage wrong": c["T"] != P["T"],
            "N stage wrong": c["N"] != P["N"],
            "Relapse predicted low-risk": (P.Relapse == 1) & top,
        }, index=P.index)
    return F


def c7(P, M, nodes, pnodes, out, log):
    F = failure_flags(P, M, nodes, pnodes)
    pats = [("ours",), ("team1",), ("team2",), ("team1", "team2"), ("ours", "team1"), ("ours", "team2"),
            ("ours", "team1", "team2")]
    names = list(F["ours"].columns)
    rows = []
    for f in names:
        X = pd.DataFrame({m: F[m][f] for m in MAIN})
        r = {"Failure": f}
        for p in pats:
            r[" & ".join(SHORT[m] for m in p) + " only" if len(p) < 3 else "All three"] = int(
                (X[list(p)].all(axis=1) & ~X[[m for m in MAIN if m not in p]].any(axis=1)).sum())
        r.update({f"Total {SHORT[m]}": int(X[m].sum()) for m in MAIN})
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "C7_failure_taxonomy.csv", index=False)
    pd.concat({m: F[m] for m in MAIN}, axis=1).to_csv(out / "C7_failure_flags_per_patient.csv")
    log.append("## C7 Failure taxonomy (exclusive intersections; patients)\n\n'Relapse predicted low-risk' = patient "
               "relapsed but the method put them in its lowest-risk tertile.\n\n" + md_table(R) + "\n")

    # upset-style table: dots for the intersection, heat cells for counts
    cnt = R[[c for c in R.columns if c.endswith(" only") or c == "All three"]].values
    fig = plt.figure(figsize=(5.6, 2.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(names), 3], width_ratios=[len(pats), 2.2], hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    vmax = cnt.max()
    ax.imshow(cnt, cmap=mpl.colors.LinearSegmentedColormap.from_list("s", ["#f4f3f0", "#1f4f8f"]), vmin=0, vmax=vmax,
              aspect="auto")
    for i in range(cnt.shape[0]):
        for j in range(cnt.shape[1]):
            ax.text(j, i, int(cnt[i, j]), ha="center", va="center", fontsize=6,
                    color="white" if cnt[i, j] > 0.55 * vmax else INK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    axt = fig.add_subplot(gs[0, 1])
    tot = R[[f"Total {SHORT[m]}" for m in MAIN]].values
    for j, m in enumerate(MAIN):
        axt.barh(np.arange(len(names)) + (j - 1) * 0.25, tot[:, j], 0.24, color=COL[m], label=SHORT[m])
    axt.set_ylim(len(names) - 0.5, -0.5)
    axt.set_yticks([])
    axt.set_xlabel("patients (total)")
    axt.legend(fontsize=5.5, loc="lower right")
    style(axt, "x")
    axd = fig.add_subplot(gs[1, 0])
    for j, p in enumerate(pats):
        on = [MAIN.index(m) for m in p]
        for i in range(3):
            axd.scatter(j, i, s=18, color=(COL[MAIN[i]] if i in on else GRID), zorder=3)
        if len(on) > 1:
            axd.plot([j, j], [min(on), max(on)], color=INK, lw=0.8, zorder=2)
    axd.set_xlim(-0.5, len(pats) - 0.5)
    axd.set_ylim(2.5, -0.5)
    axd.set_yticks(range(3))
    axd.set_yticklabels([SHORT[m] for m in MAIN])
    axd.set_xticks([])
    for s in axd.spines.values():
        s.set_visible(False)
    axd.tick_params(length=0)
    save(fig, out, "C7_failure_upset")
    return F


# ============================================================================== C8
def c8(P, M, out, log):
    X = pd.DataFrame(index=P.index)
    X["log GTVp volume"] = np.log(P.gtvp_ml.clip(lower=0.05))
    X["log GTVn volume"] = np.log(P.gtvn_ml.clip(lower=0.05))
    X["GT node count"] = P.gt_n_nodes
    X["SUVmax GTVp (rank within center)"] = P.groupby("center").suvmax_gtvp.rank(pct=True)
    X["Age"] = P.Age
    X["HPV positive"] = (P["HPV Status"] == 1).astype(float)
    X["HPV unknown"] = P["HPV Status"].isna().astype(float)
    for c in ("USZ", "CHUN"):
        X[f"Center {c} (vs CHUB)"] = (P.center == c).astype(float)
    cont = ["log GTVp volume", "log GTVn volume", "GT node count", "SUVmax GTVp (rank within center)", "Age"]
    Z = X.copy()
    Z[cont] = (Z[cont] - Z[cont].mean()) / Z[cont].std()
    rows = []
    for m in MAIN:
        c = M[m]
        for outc, y, kind in (("Dice GTVp", c.dice_GTVp, "ols"), ("Dice GTVn", c.dice_GTVn, "ols"),
                              ("N stage wrong", (c["N"] != P["N"]).astype(float), "logit"),
                              ("T stage wrong", (c["T"] != P["T"]).astype(float), "logit")):
            d = Z.join(y.rename("y")).dropna()
            cols = [k for k in Z.columns if d[k].std() > 0]
            if outc == "Dice GTVp":
                cols = [k for k in cols if k != "log GTVn volume"]
            try:
                f = (sm.OLS if kind == "ols" else sm.Logit)(d.y, sm.add_constant(d[cols])).fit(**({"disp": 0} if kind == "logit" else {}))
            except Exception as e:  # noqa: BLE001
                print(f"C8 {m} {outc}: {e}")
                continue
            ciq = f.conf_int()
            for k in cols:
                b, lo, hi = f.params[k], ciq.loc[k, 0], ciq.loc[k, 1]
                if kind == "logit":
                    b, lo, hi = np.exp(b), np.exp(lo), np.exp(hi)
                rows.append(dict(method=m, outcome=outc, covariate=k, estimate=b, lo=lo, hi=hi, p=f.pvalues[k],
                                 scale="OR" if kind == "logit" else "Δ Dice per SD / vs ref", n=len(d)))
    R = pd.DataFrame(rows)
    R.to_csv(out / "C8_hard_case_predictors.csv", index=False)
    show = R.pivot_table(index=["outcome", "covariate"], columns="method", values="estimate", sort=False)
    pv = R.pivot_table(index=["outcome", "covariate"], columns="method", values="p", sort=False)
    t = pd.DataFrame({"Outcome": [i[0] for i in show.index], "Covariate": [i[1] for i in show.index],
                      **{SHORT[m]: [f"{v:.3f}{'*' if q < 0.05 else ''}" for v, q in zip(show[m], pv[m])] for m in MAIN}})
    log.append("## C8 Hard-case predictors\n\nMultivariable models per method (continuous covariates z-scored). Dice: OLS "
               "coefficient (Δ Dice per SD); stage wrong: odds ratio. * p < 0.05. Same drivers for end-to-end and "
               "modular = shared difficulty; different drivers = paradigm-specific failure.\n\n" + md_table(t) + "\n")

    outs = ["Dice GTVp", "Dice GTVn", "N stage wrong"]
    covs = list(dict.fromkeys(R.covariate))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, o in zip(axes, outs):
        ax.axvline(1 if o.endswith("wrong") else 0, color=MUTED, lw=0.6)
        for j, m in enumerate(MAIN):
            s = R[(R.method == m) & (R.outcome == o)].set_index("covariate").reindex(covs)
            y = np.arange(len(covs)) + (j - 1) * 0.22
            ax.errorbar(s.estimate, y, xerr=[s.estimate - s.lo, s.hi - s.estimate], fmt="o", ms=2.6, color=COL[m],
                        elinewidth=0.7, capsize=0, label=SHORT[m])
        if o.endswith("wrong"):
            ax.set_xscale("log")
        ax.set_title(o + (" (odds ratio)" if o.endswith("wrong") else " (Δ per SD)"), fontsize=6.5)
        style(ax)
    axes[0].set_yticks(range(len(covs)))
    axes[0].set_yticklabels(covs, fontsize=5.5)
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=5.5, loc="lower right")
    save(fig, out, "C8_hard_case_predictors")


# ============================================================================== C9
def rank01(x):
    return pd.Series(x).rank(pct=True).values


def c9(P, M, A, out, log, n_boot, rng):
    t, e = A["time"], A["event"]
    rho = []
    for a, b in combinations(MAIN, 2):
        r, p = spearmanr(A[a]["rfs_pred"], A[b]["rfs_pred"])
        rho.append(dict(Pair=f"{SHORT[a]} – {SHORT[b]}", **{"Spearman ρ": f"{r:.2f}", "p": f"{p:.1e}"}))
    # equal-weight rank averages (pre-specified, no fitting)
    o = SHORT["ours"]
    combos = {f"{o} + 1st": ("ours", "team1"), f"{o} + 2nd": ("ours", "team2"), "1st + 2nd": ("team1", "team2"),
              "All three": ("ours", "team1", "team2")}
    R = {k: np.mean([rank01(A[m]["rfs_pred"]) for m in v], 0) for k, v in combos.items()}
    rows = []
    idx = np.arange(len(t))
    boots = {k: [] for k in list(combos) + MAIN}
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        for k in MAIN:
            boots[k].append(harrell_c(t[b], e[b], A[k]["rfs_pred"][b]))
        for k in combos:
            boots[k].append(harrell_c(t[b], e[b], R[k][b]))
    boots = {k: np.array(v) for k, v in boots.items()}
    for k in MAIN:
        c = harrell_c(t, e, A[k]["rfs_pred"])
        assert abs(c - concordance_index(t, A[k]["rfs_pred"], e)) < 1e-6, "Harrell C mismatch vs lifelines"
        rows.append(dict(Model=SHORT[k], C=fmt(c, *ci(boots[k])), **{"Δ vs best member": ""}))
    for k, v in combos.items():
        c = harrell_c(t, e, R[k])
        best = max(v, key=lambda m: harrell_c(t, e, A[m]["rfs_pred"]))
        d = boots[k] - boots[best]
        rows.append(dict(Model=k + " (rank average)", C=fmt(c, *ci(boots[k])),
                         **{"Δ vs best member": f"{c - harrell_c(t, e, A[best]['rfs_pred']):+.3f} "
                                                f"[{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}] vs {SHORT[best]}, p={p_boot(d):.3f}"}))
    log.append("## C9 Risk agreement and complementarity\n\n" + md_table(pd.DataFrame(rho)) +
               "\n\nEqual-weight average of within-cohort ranks (pre-specified, nothing fitted; %d bootstrap "
               "resamples):\n\n" % n_boot + md_table(pd.DataFrame(rows)) + "\n")

    # KM by predicted tertile per method
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.9), sharey=True)
    shades = ["#9a9893", "#5b5a56", "#1f1f1e"]
    km_rows = []
    for ax, m in zip(axes, MAIN):
        r = A[m]["rfs_pred"]
        g = pd.qcut(pd.Series(r).rank(method="first"), 3, labels=["Low risk", "Intermediate", "High risk"])
        g = g.cat.reorder_categories(["Low risk", "Intermediate", "High risk"])
        # higher rfs_pred = longer predicted survival -> top tertile = low risk
        g = pd.Series(np.select([r >= np.quantile(r, 2 / 3), r >= np.quantile(r, 1 / 3)], ["Low risk", "Intermediate"],
                                "High risk"))
        for k, lab in enumerate(["Low risk", "Intermediate", "High risk"]):
            s = (g == lab).values
            KaplanMeierFitter().fit(t[s] / 365.25, e[s], label=f"{lab} (n={s.sum()})").plot_survival_function(
                ax=ax, ci_show=False, color=shades[k], lw=1.1)
        p = multivariate_logrank_test(t, g.values, e).p_value
        km_rows.append(dict(method=m, logrank_p=p))
        ax.set_title(f"{SHORT[m]}  (log-rank p={p:.3g})", fontsize=6.5, color=COL[m])
        ax.set_xlabel("Years")
        ax.legend(fontsize=5, loc="lower left")
        style(ax, "y")
    axes[0].set_ylabel("RFS probability")
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, out, "C9_km_by_predicted_tertile")
    pd.DataFrame(km_rows).to_csv(out / "C9_km_logrank.csv", index=False)


# ============================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "out"))
    ap.add_argument("--out", default=None, help="default <data>/results")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_boot_sub", type=int, default=1000)
    ap.add_argument("--min_events", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ours", default="ours", choices=["ours", "ours_ens", "ours_ep057"],
                    help="which end-to-end model plays 'ours' in A2-C9 (default: submitted ep224)")
    ap.add_argument("--only", nargs="*", default=[], help="run only these parts, e.g. A1 B5")
    args = ap.parse_args()
    out = Path(args.out or Path(args.data) / ("results" if args.ours == "ours" else f"results_{args.ours}"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    P, M, nodes, pnodes = load(Path(args.data))
    if args.ours != "ours":  # swap roles: the chosen model becomes the reference "ours" everywhere
        M["ours"], M[args.ours] = M[args.ours], M["ours"]
        swap = {"ours": args.ours, args.ours: "ours"}
        nodes["method"] = nodes.method.replace(swap)
        pnodes["method"] = pnodes.method.replace(swap)
        for d in (LABEL, SHORT):
            d["ours"], d[args.ours] = d[args.ours], d["ours"]
        SHORT[args.ours] = "Ours-ep224"
        LABEL[args.ours] = "End-to-end submitted (ep224)"
    A = arrays(P, M)
    methods = [m for m in ALL if m in M]
    run = lambda k: not args.only or k in args.only  # noqa: E731
    log = [f"# Failure analysis: end-to-end vs modular (HECKTOR 2026 test, n = {len(P)}, events = {int(P.Relapse.sum())})\n",
           f"Reference: official test GT (final, `ground_truth_testing_updated_CHUB`). End-to-end model compared in A2–C9: **{LABEL['ours']}**. Methods: "
           + "; ".join(f"**{SHORT[m]}** = {LABEL[m]}" for m in methods) + ".\n"]
    parts = {
        "A1": lambda L: a1(A, methods, args.n_boot, rng, out, L),
        "A2": lambda L: a2(P, M, A, out, L),
        "A3": lambda L: a3(P, A, out, L, args.n_boot_sub, rng, args.min_events),
        "B4": lambda L: b4(P, M, out, L),
        "B5": lambda L: b5(P, M, out, L),
        "B6": lambda L: b6(P, nodes, pnodes, out, L),
        "C7": lambda L: c7(P, M, nodes, pnodes, out, L),
        "C8": lambda L: c8(P, M, out, L),
        "C9": lambda L: c9(P, M, A, out, L, args.n_boot, rng),
    }
    (out / "sections").mkdir(exist_ok=True)
    for k, fn in parts.items():
        if run(k):
            L = []
            fn(L)
            (out / "sections" / f"{k}.md").write_text("\n".join(L))
            print(f"[{k}] done", flush=True)
    # summary = header + every section available (so parts can be (re)run separately)
    secs = [(out / "sections" / f"{k}.md").read_text() for k in parts if (out / "sections" / f"{k}.md").is_file()]
    (out / "summary.md").write_text("\n".join(log + secs))
    print("\n".join(log + secs))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
