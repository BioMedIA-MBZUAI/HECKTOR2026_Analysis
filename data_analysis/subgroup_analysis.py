#!/usr/bin/env python3
"""
Test-set subgroup analysis of the challenge model (segmentation + T/N staging + RFS prognosis).

Input : <run>/test_results/predictions.csv  (written by run_loco.py / the challenge run)
        clinical_tnm_sources.csv            (sex, age, HPV, center, EHR vs regenerated TN)
Output: tables/subgroups_test.csv / .md, figures/subgroups_test.{pdf,png}

Subgroups: sex, age (<=60 / 60-70 / >70), HPV (positive / negative / unknown), center,
           GTVp and GTVn ground-truth volume (test-set tertiles; GTVn adds "no nodes"),
           TN label changed by regeneration (EHR != regenerated) for T and for N.
Metrics  : Dice GTVp / GTVn (patients with that structure in the ground truth only, as in the challenge log),
           T and N accuracy + balanced accuracy (vs the regenerated labels = challenge ground truth),
           Harrell's C for RFS (only if the subgroup has >= --min_events events, else "n.e.").
CIs      : percentile bootstrap within the subgroup (--n_boot).
p_het    : permutation test of heterogeneity per factor x metric: statistic = max - min of the subgroup
           metric across the factor's (estimable) levels, labels permuted --n_perm times. Exploratory, unadjusted.
Notes    : Gender is coded 1 = male, 0 = female (82 % "1", consistent with head-and-neck cancer).
           "HPV unknown" includes every USZ patient, so it is largely a center effect.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
RUN = Path("/nfs-stor/shahad.hardan/runs_hecktor2026_challenge/"
           "unet_tnshallow_coxdeep_challenge_ep300_bs2_lr2e-4_160x160x224_T4c_w0.25-0.35-0.40")
TMAP = {"T0": 0, "T1": 0, "T2": 1, "T3": 2, "T4": 3}
NMAP = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}

def dice(d, s, full=True, lb=True):
    """lb=True: HECKTOR 2026 LEADERBOARD Dice = mean of per-patient Dice over all patients of the group (absent in GT
    and prediction = 1, false positive on absent GT = 0; reproduces the published leaderboard). lb=False: aggregated
    Dice 2*sum(TP)/sum(GT+pred) (secondary). full: GT counted in the full volume (crop bias removed) vs inside the
    model crop. Falls back to the mean per-case Dice over GT-present patients without voxel-count columns."""
    if f"{s}_inter_voxels" in d:
        gt = d[f"{s}_gt_voxels_full"] if (full and f"{s}_gt_voxels_full" in d) else d[f"{s}_gt_voxels"]
        if lb:
            den = gt + d[f"{s}_pred_voxels"]
            return float(np.where(den > 0, 2 * d[f"{s}_inter_voxels"] / den.clip(lower=1), 1.0).mean())
        if gt.sum() == 0:      # e.g. the "No nodes" subgroup: Dice is 0 by construction, not informative
            return np.nan
        den = (gt + d[f"{s}_pred_voxels"]).sum()
        return 2 * d[f"{s}_inter_voxels"].sum() / den
    x = d.loc[d[f"{s}_gt_voxels"] > 0, f"Dice_{s}"]
    return x.mean() if len(x) >= 3 else np.nan


METRICS = [  # key, label, function(df) -> float, row filter
    ("dice_p", "Dice GTVp", lambda d: dice(d, "GTVp"), None),                     # leaderboard definition
    ("dice_n", "Dice GTVn", lambda d: dice(d, "GTVn"), None),
    ("dice_p_agg", "Dice GTVp (agg.)", lambda d: dice(d, "GTVp", lb=False), None),
    ("dice_n_agg", "Dice GTVn (agg.)", lambda d: dice(d, "GTVn", lb=False), None),
    ("dice_p_crop", "Dice GTVp (agg., in crop)", lambda d: dice(d, "GTVp", full=False, lb=False), None),
    ("dice_n_crop", "Dice GTVn (agg., in crop)", lambda d: dice(d, "GTVn", full=False, lb=False), None),
    ("t_acc", "T accuracy", lambda d: (d.T_true == d.T_pred).mean(), None),
    ("n_acc", "N accuracy", lambda d: (d.N_true == d.N_pred).mean(), None),
    ("t_bacc", "T balanced acc.", lambda d: balanced_accuracy_score(d.T_true, d.T_pred), None),
    ("n_bacc", "N balanced acc.", lambda d: balanced_accuracy_score(d.N_true, d.N_pred), None),
    ("cindex", "RFS C-index", lambda d: concordance_index_censored(
        d.RFS_event.astype(bool).values, d.RFS_time.values, d.Risk_score.values)[0], None),
]
PLOT_METRICS = ["dice_p", "dice_n", "t_acc", "n_acc", "cindex"]

INK, INK_MUTED, GRID, POINT = "#1f1f1e", "#6b6b68", "#e4e3df", "#256abf"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6.5,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(pred_csv, table):
    p = pd.read_csv(pred_csv)
    c = pd.read_csv(table).set_index("PatientID")
    c = c.drop(columns=[x for x in ["T_pred", "N_pred", "T_rule", "N_rule"] if x in c])
    d = p.join(c, on="PatientID")
    full = HERE / "tables" / "gt_voxels_full.csv"   # from gt_voxels_full.py (undoes the crop bias of Dice)
    if full.exists() and "GTVp_gt_voxels_full" not in d:   # ensemble predictions already carry them
        d = d.join(pd.read_csv(full).set_index("PatientID")[["GTVp_gt_voxels_full", "GTVn_gt_voxels_full"]],
                   on="PatientID")
    assert d.center.notna().all(), "patients missing from the clinical table"
    assert (d.T_true == d.T_regen.map(TMAP)).all() and (d.N_true == d.N_regen.map(NMAP)).all(), \
        "prediction ground truth is not the regenerated TN"
    assert np.allclose(d.RFS_time, d.RFS) and (d.RFS_event == d.Relapse).all()

    d["Sex"] = d.Gender.map({1.0: "Male", 0.0: "Female"})
    d["Age"] = pd.cut(d["Age"], [0, 60, 70, 200], labels=["≤ 60", "61–70", "> 70"]).astype(str)
    d["HPV"] = d["HPV Status"].map({1.0: "Positive", 0.0: "Negative"}).fillna("Unknown")
    d["Center"] = d.center
    # size groups from the FULL GT (a few patients have GT only outside the model crop, e.g. USZ-097)
    for s, none, col in (("GTVp", "None", "GTVp volume"), ("GTVn", "No nodes", "GTVn volume")):
        v = d[f"{s}_gt_voxels_full"] if f"{s}_gt_voxels_full" in d else d[f"{s}_gt_voxels"]
        q = v[v > 0].quantile([1 / 3, 2 / 3]).values
        d[col] = np.select([v == 0, v <= q[0], v <= q[1]], [none, "Small", "Medium"], "Large")
    d["T relabelled"] = np.where(d.T_ehr != d.T_regen, "Changed", "Unchanged")
    d["N relabelled"] = np.where(d.N_ehr != d.N_regen, "Changed", "Unchanged")
    return d


FACTORS = {
    "Sex": ["Male", "Female"],
    "Age": ["≤ 60", "61–70", "> 70"],
    "HPV": ["Positive", "Negative", "Unknown"],
    "Center": ["CHUB", "USZ", "CHUN"],
    "GTVp volume": ["Small", "Medium", "Large"],          # "None" (T0, 6 pts) has no Dice/size; kept out
    "GTVn volume": ["No nodes", "Small", "Medium", "Large"],
    "T relabelled": ["Unchanged", "Changed"],
    "N relabelled": ["Unchanged", "Changed"],
}


def metric(d, key, min_events):
    _, _, f, flt = next(m for m in METRICS if m[0] == key)
    if flt is not None:
        d = d[flt(d)]
    if len(d) < 3:
        return np.nan
    if key == "cindex" and d.RFS_event.sum() < min_events:
        return np.nan
    if key.endswith("bacc") and d[("T" if key[0] == "t" else "N") + "_true"].nunique() < 2:
        return np.nan
    return float(f(d))


def boot_ci(d, key, n_boot, rng, min_events):
    if np.isnan(metric(d, key, min_events)):
        return np.nan, np.nan
    vals = []
    idx = np.arange(len(d))
    for _ in range(n_boot):
        b = d.iloc[rng.choice(idx, len(idx))]
        v = metric(b, key, 2 if key == "cindex" else min_events)  # inside bootstrap only require >= 2 events
        if not np.isnan(v):
            vals.append(v)
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def p_het(d, factor, levels, key, n_perm, rng, min_events):
    sub = d[d[factor].isin(levels)]
    def spread(lab):
        v = [metric(sub[lab == l], key, min_events) for l in levels]
        v = [x for x in v if not np.isnan(x)]
        return max(v) - min(v) if len(v) >= 2 else np.nan
    lab = sub[factor].values
    obs = spread(lab)
    if np.isnan(obs):
        return np.nan
    null = np.array([spread(rng.permutation(lab)) for _ in range(n_perm)])
    null = null[~np.isnan(null)]
    return float((1 + (null >= obs - 1e-12).sum()) / (1 + len(null)))


def forest(res, overall, out_stem):
    rows = res[res.level != "All"]
    # y layout: factor header rows + level rows
    ylab, ypos, headers, y = [], [], [], 0
    for fac in FACTORS:
        headers.append((y, fac))
        y += 1
        for _, r in rows[rows.factor == fac].iterrows():
            ylab.append((y, r))
            y += 1
        y += 0.4
    ny = y
    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(7.2, 0.155 * ny + 0.9), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, key in zip(axes, PLOT_METRICS):
        lab = next(m[1] for m in METRICS if m[0] == key)
        ax.axvline(overall[key], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
        for yy, r in ylab:
            v, lo, hi = r[key], r[f"{key}_lo"], r[f"{key}_hi"]
            if np.isnan(v):
                ax.text(overall[key], yy, "n.e.", ha="center", va="center", fontsize=5.5, color=INK_MUTED)
                continue
            ax.plot([lo, hi], [yy, yy], color=POINT, lw=1.0, solid_capstyle="round")
            ax.plot(v, yy, "o", ms=3.6, color=POINT, mec="white", mew=0.6, zorder=3)
        for yy, fac in headers:
            p = res[(res.factor == fac)][f"{key}_p_het"].dropna()
            if len(p):
                ax.text(1.0, yy, f"p={p.iloc[0]:.2f}" if p.iloc[0] >= 0.01 else "p<0.01",
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.3,
                        color=INK if p.iloc[0] < 0.05 else INK_MUTED,
                        fontweight="bold" if p.iloc[0] < 0.05 else "normal")
        ax.set_title(lab, color=INK, pad=4)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, pad=1)
        for k in ["top", "right", "left"]:
            ax.spines[k].set_visible(False)
        lo = np.nanmin(rows[f"{key}_lo"]); hi = np.nanmax(rows[f"{key}_hi"])
        pad = 0.05 * (hi - lo)
        ax.set_xlim(max(0, lo - pad), min(1, hi + pad) + 0.12 * (hi - lo))
    ticks = [yy for yy, _ in headers] + [yy for yy, _ in ylab]
    labels = [f"$\\bf{{{fac.replace(' ', '~')}}}$" for _, fac in headers] + \
             [f"{r.level}  (n={int(r.n)}, ev={int(r.events)})" for _, r in ylab]
    axes[0].set_yticks(ticks, labels)
    axes[0].set_ylim(ny - 0.6, -0.8)
    for t, (yy, _) in zip(axes[0].get_yticklabels()[len(headers):], ylab):
        t.set_color(INK)
    fig.text(0.5, 0.005, "Points: subgroup estimate with bootstrap 95% CI; dashed line: whole test set; "
             "n.e.: not estimable (C-index needs ≥ 10 events); p: permutation test of heterogeneity (unadjusted).",
             ha="center", va="bottom", fontsize=5.3, color=INK_MUTED)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"{out_stem}.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", default=str(RUN / "test_results" / "predictions.csv"))
    ap.add_argument("--table", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--min_events", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="test")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    d = load(args.pred_csv, args.table)

    rows = []
    groups = [("Overall", "All", d)] + [(f, l, d[d[f] == l]) for f, lv in FACTORS.items() for l in lv]
    for fac, lev, g in groups:
        r = dict(factor=fac, level=lev, n=len(g), events=int(g.RFS_event.sum()),
                 n_gtvp=int((g.GTVp_gt_voxels > 0).sum()), n_gtvn=int((g.GTVn_gt_voxels > 0).sum()))
        for key, *_ in METRICS:
            r[key] = metric(g, key, args.min_events)
            r[f"{key}_lo"], r[f"{key}_hi"] = boot_ci(g, key, args.n_boot, rng, args.min_events)
        rows.append(r)
    res = pd.DataFrame(rows)
    for fac, lv in FACTORS.items():
        for key, *_ in METRICS:
            res.loc[res.factor == fac, f"{key}_p_het"] = p_het(d, fac, lv, key, args.n_perm, rng, args.min_events)
        print(f"  p_het done: {fac}", flush=True)

    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    res.to_csv(HERE / "tables" / f"subgroups_{args.tag}.csv", index=False)

    def cell(r, k):
        if np.isnan(r[k]):
            return "n.e."
        return f"{r[k]:.3f} [{r[f'{k}_lo']:.2f}, {r[f'{k}_hi']:.2f}]"
    keys = [m[0] for m in METRICS]
    names = [m[1] for m in METRICS]
    md = ["| Factor | Level | n | Events | " + " | ".join(names) + " |",
          "|---|---|---|---|" + "---|" * len(keys)]
    for fac in ["Overall"] + list(FACTORS):
        g = res[res.factor == fac]
        for i, (_, r) in enumerate(g.iterrows()):
            md.append(f"| {fac if i == 0 else ''} | {r.level} | {r.n} | {r.events} | "
                      + " | ".join(cell(r, k) for k in keys) + " |")
        if fac != "Overall":
            ps = [g[f"{k}_p_het"].iloc[0] for k in keys]
            md.append(f"| | *p heterogeneity* | | | " + " | ".join(
                "–" if np.isnan(p) else (f"**{p:.3f}**" if p < 0.05 else f"{p:.3f}") for p in ps) + " |")
    hdr = (f"# Test-set subgroup analysis\n\nPredictions: `{args.pred_csv}`\n\n" +
           ("Dice GTVx = HECKTOR 2026 leaderboard Dice (mean per-patient Dice over all patients of the subgroup; absent in GT "
             "and prediction = 1, false positive on absent GT = 0; GT in the full 1 mm volume; plotted). '(agg.)' = aggregated "
             "Dice 2·ΣTP/Σ(GT+pred), full volume; '(agg., in crop)' = aggregated with GT inside the model crop only. " if "GTVp_inter_voxels" in d else "Dice = mean per-case Dice over GT-present patients (no voxel counts in predictions). ") + f"Accuracy vs regenerated TN. "
           f"C-index only with ≥ {args.min_events} events (n.e. otherwise). 95% bootstrap CIs ({args.n_boot}); "
           f"p heterogeneity = permutation test on the max−min spread across levels ({args.n_perm}), unadjusted.\n\n")
    (HERE / "tables" / f"subgroups_{args.tag}.md").write_text(hdr + "\n".join(md) + "\n")
    print(hdr + "\n".join(md))

    overall = res[res.level == "All"].iloc[0]
    forest(res, overall, HERE / "figures" / f"subgroups_{args.tag}")


if __name__ == "__main__":
    main()
