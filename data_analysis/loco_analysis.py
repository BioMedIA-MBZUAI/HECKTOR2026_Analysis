#!/usr/bin/env python3
"""
Leave-one-center-out (LOCO) results: fair per-center comparison.

Why not subsample every center to a fixed n: a random subsample is an unbiased but noisier estimate of the
same per-center value (mean of many draws = the full-center value), and at n=40 most centers would have
< 10 relapses, so the C-index becomes unusable. Unequal sizes are handled here with:
  * per-center estimates on ALL held-out patients + percentile bootstrap 95% CIs (precision is visible),
  * two summaries: MACRO = mean over centers (each center counts once; the fair headline) and
    POOLED = all held-out patients together (dominated by MDA), both with bootstrap CIs,
  * case-mix adjustment for Dice: OLS  Dice ~ center + log(GT volume)  -> center means at the average volume,
  * balanced accuracy for T/N (plain accuracy rewards centers dominated by one stage),
  * C-index only for centers with >= --min_events relapses ("n.e." otherwise),
  * the training-set size of each fold (holding out MDA removes ~40 % of the training data).

Input : <loco_run>/heldout_<C>/test_results/predictions.csv and split.json; clinical_tnm_sources.csv
Output: tables/loco_centers.csv / .md, figures/loco_centers_funnel.{pdf,png} (+ forest loco_centers.* with --forest)
"""
from __future__ import annotations

import argparse
import warnings
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import balanced_accuracy_score
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
warnings.simplefilter("ignore", FutureWarning)  # pandas groupby.apply deprecation (harmless)
LOCO = Path("/nfs-stor/shahad.hardan/runs_hecktor2026_loco/"
            "unet_tnshallow_coxdeep_regenT_ep300_bs2_lr2e-4_160x160x224_T4c_w0.25-0.35-0.40_valstrat")
ALL_CENTERS = ["CHB", "CHUB", "CHUM", "CHUN", "CHUP", "CHUS", "CHUV", "HGJ", "HMR", "MDA", "USZ"]
TMAP = {"T0": 0, "T1": 0, "T2": 1, "T3": 2, "T4": 3}
NMAP = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}

METRICS = [  # key, label
    ("dice_p", "Dice GTVp"), ("dice_n", "Dice GTVn"),
    ("t_bacc", "T balanced acc."), ("n_bacc", "N balanced acc."), ("cindex", "RFS C-index"),
]
EXTRA = [("t_acc", "T accuracy"), ("n_acc", "N accuracy"),
         ("dice_p_agg", "Dice GTVp (agg.)"), ("dice_n_agg", "Dice GTVn (agg.)"),
         ("dice_p_crop", "Dice GTVp (agg., in crop)"), ("dice_n_crop", "Dice GTVn (agg., in crop)")]

INK, INK_MUTED, GRID, POINT, SUMM = "#1f1f1e", "#6b6b68", "#e4e3df", "#256abf", "#0d366b"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6.5,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def dice(d, s, full=True, lb=True):
    """lb=True: HECKTOR 2026 LEADERBOARD Dice = mean of per-patient Dice over ALL patients of the group (absent in GT
    and prediction = 1, false positive on absent GT = 0; reproduces the published leaderboard). lb=False: aggregated
    Dice 2*sum(intersection) / sum(gt + pred) (secondary). Falls back to the mean per-case Dice over GT-present
    patients when predictions.csv predates the voxel-count columns."""
    if f"{s}_inter_voxels" in d:
        gt = d[f"{s}_gt_voxels_full"] if (full and f"{s}_gt_voxels_full" in d) else d[f"{s}_gt_voxels"]
        if lb:
            den = gt + d[f"{s}_pred_voxels"]
            return float(np.where(den > 0, 2 * d[f"{s}_inter_voxels"] / den.clip(lower=1), 1.0).mean())
        den = (gt + d[f"{s}_pred_voxels"]).sum()
        return 2 * d[f"{s}_inter_voxels"].sum() / den if den > 0 else 1.0
    x = d.loc[d[f"{s}_gt_voxels"] > 0, f"Dice_{s}"]
    return x.mean() if len(x) >= 3 else np.nan


def metric(d, key, min_events):
    if key in ("dice_p", "dice_n"):          # leaderboard Dice, full-volume GT (crop bias removed)
        return dice(d, "GTVp" if key == "dice_p" else "GTVn")
    if key in ("dice_p_agg", "dice_n_agg"):  # aggregated Dice, full-volume GT
        return dice(d, "GTVp" if key == "dice_p_agg" else "GTVn", lb=False)
    if key in ("dice_p_crop", "dice_n_crop"):  # aggregated Dice, GT inside the model crop only
        return dice(d, "GTVp" if key == "dice_p_crop" else "GTVn", full=False, lb=False)
    if key in ("t_acc", "n_acc"):
        s = key[0].upper()
        return (d[f"{s}_true"] == d[f"{s}_pred"]).mean()
    if key in ("t_bacc", "n_bacc"):
        s = key[0].upper()
        return balanced_accuracy_score(d[f"{s}_true"], d[f"{s}_pred"]) if d[f"{s}_true"].nunique() >= 2 else np.nan
    if key == "cindex":
        if d.RFS_event.sum() < min_events:
            return np.nan
        return concordance_index_censored(d.RFS_event.astype(bool).values, d.RFS_time.values, d.Risk_score.values)[0]
    raise KeyError(key)


def load(run, table):
    clin = pd.read_csv(table).set_index("PatientID")[["center", "T_regen", "N_regen", "RFS", "Relapse"]]
    frames, train_n, missing = [], {}, []
    for c in ALL_CENTERS:
        f = run / f"heldout_{c}" / "test_results" / "predictions.csv"
        if not f.exists():
            missing.append(c)
            continue
        p = pd.read_csv(f).join(clin, on="PatientID")
        assert (p.center == c).all(), f"{c}: predictions contain other centers"
        assert (p.T_true == p.T_regen.map(TMAP)).all() and (p.N_true == p.N_regen.map(NMAP)).all(), \
            f"{c}: ground truth is not the regenerated TN"
        known = p.Relapse.notna()
        for pid in p.loc[~known, "PatientID"]:
            print(f"NOTE: {pid} has no outcome in the clinical table but one in the LOCO predictions (kept as predicted)")
        assert np.allclose(p.RFS_time[known], p.RFS[known]) and (p.RFS_event[known] == p.Relapse[known]).all(), \
            f"{c}: outcome mismatch"
        s = json.load(open(run / f"heldout_{c}" / "split.json"))
        train_n[c] = (len(s["train_pids"]), len(s["val_pids"]))
        frames.append(p)
    d = pd.concat(frames, ignore_index=True)
    full = HERE / "tables" / "gt_voxels_full.csv"   # from gt_voxels_full.py (undoes the crop bias of Dice)
    if full.exists():
        d = d.join(pd.read_csv(full).set_index("PatientID")[["GTVp_gt_voxels_full", "GTVn_gt_voxels_full"]],
                   on="PatientID")
        assert d.GTVp_gt_voxels_full.notna().all()
    else:
        print("NOTE: tables/gt_voxels_full.csv missing - Dice keeps the crop bias (run gt_voxels_full.py)")
    return d, train_n, missing


def adjusted_dice(d, which, rng, n_boot):
    """Center means of Dice at the average log GT volume (OLS with center fixed effects)."""
    col, vox = (("Dice_GTVp", "GTVp_gt_voxels") if which == "p" else ("Dice_GTVn", "GTVn_gt_voxels"))
    x = d[d[vox] > 0][["center", col, vox]].rename(columns={col: "dice"})
    x["logv"] = np.log(x[vox])
    m0 = x.logv.mean()
    centers = sorted(x.center.unique())

    def fit(df):
        r = smf.ols("dice ~ C(center) + logv", data=df).fit()
        new = pd.DataFrame({"center": centers, "logv": m0})
        return pd.Series(r.predict(new).values, index=centers), r
    est, r = fit(x)
    boots = []
    for _ in range(n_boot):  # resample patients within each center
        b = x.groupby("center", group_keys=False).apply(lambda g: g.sample(len(g), replace=True,
                                                                         random_state=int(rng.integers(1 << 31))))
        boots.append(fit(b)[0])
    boots = pd.DataFrame(boots)
    return est, boots.quantile(0.025), boots.quantile(0.975), r.params["logv"], r.pvalues["logv"]


def funnel_limits(d, key, sizes, n_sim, rng, min_events):
    """Funnel control limits under 'every center performs like the pooled held-out cohort': for each size, draw that
    many patients (with replacement) from all held-out patients and take the 0.1/2.5/97.5/99.9 percentiles of the
    metric. For the C-index the size is the number of relapses; each draw has that many events plus censored
    patients in the pooled ratio. Metric-agnostic, so it also works for balanced accuracy and the C-index."""
    ev, ce = d[d.RFS_event == 1], d[d.RFS_event == 0]
    ratio = len(ce) / len(ev)
    out = []
    for n in sizes:
        v = []
        for _ in range(n_sim):
            if key == "cindex":
                b = pd.concat([ev.iloc[rng.integers(0, len(ev), n)],
                               ce.iloc[rng.integers(0, len(ce), max(int(round(n * ratio)), 1))]])
                v.append(metric(b, key, 2))
            else:
                v.append(metric(d.iloc[rng.integers(0, len(d), n)], key, min_events))
        out.append(np.nanpercentile(v, [0.1, 2.5, 97.5, 99.9]))
    out = np.array(out)
    # smooth the Monte-Carlo noise with the usual funnel shape  limit = a + b / sqrt(n)
    X = np.c_[np.ones(len(sizes)), 1 / np.sqrt(np.asarray(sizes, float))]
    return X @ np.linalg.lstsq(X, out, rcond=None)[0]


def place_labels(ax, xs, ys, names, cols=None):
    """Greedy non-overlapping labels: try offsets (points) around each point, keep the first free one."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[xs, ys])
    taken = [mpl.transforms.Bbox.from_extents(x - 5, y - 5, x + 5, y + 5) for x, y in pts]
    offs = [(4, 2, "left", "bottom"), (4, -2, "left", "top"), (-4, 2, "right", "bottom"), (-4, -2, "right", "top"),
            (0, 5, "center", "bottom"), (0, -5, "center", "top"), (4, 9, "left", "bottom"), (4, -9, "left", "top"),
            (-4, 9, "right", "bottom"), (-4, -9, "right", "top"), (0, 13, "center", "bottom"),
            (0, -13, "center", "top")]
    order = sorted(range(len(names)), key=lambda i: pts[i][0])
    for i in order:
        for dx, dy, ha, va in offs:
            tr = mpl.transforms.offset_copy(ax.transData, fig=fig, x=dx, y=dy, units="points")
            col = cols[i] if cols else INK
            t = ax.text(xs[i], ys[i], names[i], transform=tr, ha=ha, va=va, fontsize=5.2, color=col, zorder=4,
                        fontweight="bold" if cols and col != FS["ink"] else "normal")
            bb = t.get_window_extent(r).expanded(1.05, 1.1)
            box = ax.get_window_extent(r)
            inside = box.x0 <= bb.x0 and bb.x1 <= box.x1 and box.y0 <= bb.y0 and bb.y1 <= box.y1
            if inside and not any(bb.overlaps(o) for o in taken):
                taken.append(bb)
                if abs(dy) > 6:  # far from its point: thin leader line
                    ax.annotate("", (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points",
                                arrowprops=dict(arrowstyle="-", color=FS["gray"], lw=0.4, shrinkA=0, shrinkB=2.5))
                break
            t.remove()
        else:
            ax.text(xs[i], ys[i], names[i], transform=mpl.transforms.offset_copy(ax.transData, fig=fig, x=4, y=2,
                    units="points"), fontsize=5.2, color=INK, zorder=4)


# paper figure style (shared palette)
FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5",
          good="#2A9D8F", bad="#E76F51")


def add_cards(fig, axes, left=0.052, right=0.012, bottom=0.085, top=0.045):
    """Equal-sized rounded cards (fill/edge from FS) behind each axes: a fixed margin around the axes box leaves
    room for tick labels, x label and title, so every card has the same size."""
    for ax in axes:
        bb = ax.get_position()
        fig.patches.append(mpl.patches.FancyBboxPatch(
            (bb.x0 - left, bb.y0 - bottom), bb.width + left + right, bb.height + bottom + top,
            boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure, fc=FS["card"], ec=FS["edge"],
            lw=0.6, zorder=-10))


def funnel_plot(res, d, centers, args, rng, agg):
    """One panel per metric: center value vs center size (patients; relapses for the C-index), pooled line, 95 % and
    99.8 % funnel limits. Centers above/below the 95 % limits are coloured (better/worse than expected)."""
    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": FS["gray"], "xtick.color": FS["muted"],
                         "ytick.color": FS["muted"], "axes.labelcolor": FS["ink"], "text.color": FS["ink"]})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.62, wspace=0.36))
    axes = axes.ravel()
    C = res[res.center.isin(centers)].set_index("center")
    pooled = res.set_index("center").loc["POOLED (all patients)"]
    labelled = []
    for i, (ax, (k, lab)) in enumerate(zip(axes, METRICS)):
        ax.set_facecolor(FS["card"])
        xcol = "events" if k == "cindex" else "n"
        pts = C[C[k].notna()]
        lo_x = max(int(pts[xcol].min() * 0.8), 2 if k == "cindex" else 5)
        hi_x = int(max(pts[xcol].max() * 1.6, lo_x + 1))
        sizes = np.unique(np.geomspace(lo_x, hi_x, 28).round().astype(int))
        L = funnel_limits(d, k, sizes, args.n_sim, rng, args.min_events)
        ax.fill_between(sizes, L[:, 0], L[:, 3], color=FS["gray"], alpha=0.16, lw=0, zorder=0)
        ax.fill_between(sizes, L[:, 1], L[:, 2], color=FS["gray"], alpha=0.30, lw=0, zorder=0)
        for j in (1, 2):
            ax.plot(sizes, L[:, j], color=FS["gray"], lw=0.6, zorder=1)
        for j in (0, 3):
            ax.plot(sizes, L[:, j], color=FS["gray"], lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
        ax.axhline(pooled[k], color=FS["ink"], lw=0.9, zorder=2)
        cols = []
        for c, r in pts.iterrows():
            lo95, hi95 = np.interp(r[xcol], sizes, L[:, 1]), np.interp(r[xcol], sizes, L[:, 2])
            col = FS["good"] if r[k] > hi95 else FS["bad"] if r[k] < lo95 else FS["ink"]
            cols.append(col)
            ax.plot(r[xcol], r[k], "o", ms=4.2 if col != FS["ink"] else 3.4, color=col, mec="white", mew=0.5,
                    zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xticks([t for t in (2, 5, 10, 20, 50, 100, 200, 400) if lo_x <= t <= hi_x])
        ax.set_xlim(lo_x, hi_x)
        ax.set_xlabel("Relapses in held-out center" if k == "cindex" else "Patients in held-out center",
                      fontsize=6.2)
        ax.set_title(f"$\\bf{{{'abcde'[i]}}}$   {lab}", loc="left", fontsize=7.2, color=FS["ink"], pad=5)
        ax.grid(axis="y", color="white", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, pad=1.5, labelsize=5.8)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
        labelled.append((ax, pts[xcol].values, pts[k].values, list(pts.index), cols))
    for a in labelled:  # after all axes are final
        place_labels(*a)
    ax = axes[-1]
    ax.axis("off")
    h = [mpl.lines.Line2D([], [], color=FS["ink"], lw=0.9),
         mpl.patches.Patch(color=FS["gray"], alpha=0.30 + 0.16 * 0.7), mpl.patches.Patch(color=FS["gray"], alpha=0.16),
         mpl.lines.Line2D([], [], ls="", marker="o", ms=3.4, color=FS["ink"], mec="white", mew=0.5),
         mpl.lines.Line2D([], [], ls="", marker="o", ms=4.2, color=FS["good"], mec="white", mew=0.5),
         mpl.lines.Line2D([], [], ls="", marker="o", ms=4.2, color=FS["bad"], mec="white", mew=0.5)]
    ax.legend(h, ["Pooled (all held-out patients)", "95% limits", "99.8% limits", "Center within 95% limits",
                  "Above 95% limits", "Below 95% limits"], loc="center left", fontsize=6.2, frameon=False,
              labelcolor=FS["ink"], handlelength=1.6, borderaxespad=0)
    add_cards(fig, axes[:-1])
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / "figures" / f"loco_centers_funnel.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", HERE / "figures" / "loco_centers_funnel.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=str(LOCO))
    ap.add_argument("--table", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--min_events", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_sim", type=int, default=1000, help="draws per size for the funnel limits")
    ap.add_argument("--funnel_only", action="store_true", help="redraw the funnel from tables/loco_centers.csv")
    ap.add_argument("--forest", action="store_true", help="also draw the old forest plot (figures/loco_centers.*)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    d, train_n, missing = load(Path(args.run_dir), args.table)
    if missing:
        print(f"NOTE: no predictions for {missing} (not finished) - excluded")
    centers = [c for c in ALL_CENTERS if c in d.center.unique()]
    if args.funnel_only:
        funnel_plot(pd.read_csv(HERE / "tables" / "loco_centers.csv"), d, centers, args, rng,
                    "GTVp_inter_voxels" in d)
        return
    by = {c: d[d.center == c].reset_index(drop=True) for c in centers}
    keys = [k for k, _ in METRICS + EXTRA]

    # ---- per-center estimates + bootstrap; macro/pooled from the SAME resamples
    est = {c: {k: metric(by[c], k, args.min_events) for k in keys} for c in centers}
    boot = {c: {k: [] for k in keys} for c in centers}
    macro_b, pooled_b = {k: [] for k in keys}, {k: [] for k in keys}
    for _ in range(args.n_boot):
        bs = {c: by[c].iloc[rng.integers(0, len(by[c]), len(by[c]))] for c in centers}
        allb = pd.concat(bs.values())
        for k in keys:
            vals = []
            for c in centers:
                v = metric(bs[c], k, 2 if k == "cindex" else args.min_events)
                boot[c][k].append(v)
                if not np.isnan(est[c][k]):
                    vals.append(v)
            macro_b[k].append(np.nanmean(vals) if vals else np.nan)
            pooled_b[k].append(metric(allb, k, args.min_events))
    ci = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5)) if np.isfinite(a).any() else (np.nan, np.nan)

    rows = []
    for c in centers:
        g = by[c]
        r = dict(center=c, n=len(g), events=int(g.RFS_event.sum()), n_train=train_n[c][0], n_val=train_n[c][1])
        for k in keys:
            r[k] = est[c][k]
            r[f"{k}_lo"], r[f"{k}_hi"] = ci(np.array(boot[c][k])) if not np.isnan(est[c][k]) else (np.nan, np.nan)
        rows.append(r)
    res = pd.DataFrame(rows)
    for name, bdict in [("MACRO (mean of centers)", macro_b), ("POOLED (all patients)", pooled_b)]:
        r = dict(center=name, n=len(d), events=int(d.RFS_event.sum()), n_train=np.nan, n_val=np.nan)
        for k in keys:
            if name.startswith("MACRO"):
                r[k] = np.nanmean([est[c][k] for c in centers if not np.isnan(est[c][k])])
            else:
                r[k] = metric(d, k, args.min_events)
            r[f"{k}_lo"], r[f"{k}_hi"] = ci(np.array(bdict[k]))
        res = pd.concat([res, pd.DataFrame([r])], ignore_index=True)
    res["macro_cindex_centers"] = ", ".join(c for c in centers if not np.isnan(est[c]["cindex"]))

    # ---- case-mix adjusted Dice
    adj_info = {}
    for w in ["p", "n"]:
        e, lo, hi, slope, pv = adjusted_dice(d, w, rng, min(args.n_boot, 500))
        res[f"dice_{w}_adj"] = res.center.map(e)
        res[f"dice_{w}_adj_lo"] = res.center.map(lo)
        res[f"dice_{w}_adj_hi"] = res.center.map(hi)
        adj_info[w] = (slope, pv)
        # spread of centers before / after adjustment
        raw = res.loc[res.center.isin(centers), f"dice_{w}"]
        adj = res.loc[res.center.isin(centers), f"dice_{w}_adj"]
        print(f"Dice GTV{w}: slope per log-volume = {slope:+.3f} (p={pv:.1e}); center SD raw {raw.std():.3f} "
              f"-> adjusted {adj.std():.3f}; range raw {raw.max() - raw.min():.3f} -> adjusted {adj.max() - adj.min():.3f}")

    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    res.to_csv(HERE / "tables" / "loco_centers.csv", index=False)

    # ---- markdown table
    def cell(r, k):
        return "n.e." if np.isnan(r[k]) else f"{r[k]:.3f} [{r[f'{k}_lo']:.2f}, {r[f'{k}_hi']:.2f}]"
    cols = [("dice_p", "Dice GTVp"), ("dice_p_agg", "Dice GTVp (agg.)"), ("dice_p_crop", "Dice GTVp (agg., crop)"),
            ("dice_p_adj", "Dice GTVp (size-adj.)"),
            ("dice_n", "Dice GTVn"), ("dice_n_agg", "Dice GTVn (agg.)"), ("dice_n_crop", "Dice GTVn (agg., crop)"),
            ("dice_n_adj", "Dice GTVn (size-adj.)"), ("t_bacc", "T bal. acc."), ("n_bacc", "N bal. acc."),
            ("cindex", "C-index")]
    md = ["| Held-out center | n test | Events | n train | " + " | ".join(l for _, l in cols) + " |",
          "|---|---|---|---|" + "---|" * len(cols)]
    for _, r in res.iterrows():
        nt = "" if pd.isna(r.n_train) else int(r.n_train)
        md.append(f"| {r.center} | {r.n} | {r.events} | {nt} | " +
                  " | ".join(cell(r, k) if k in r and not (isinstance(r[k], float) and np.isnan(r[k]) and k.endswith('adj'))
                             else "–" for k, _ in cols) + " |")
    agg = "GTVp_inter_voxels" in d
    hdr = (f"# LOCO per-center results\n\nRun: `{args.run_dir}`\n\n"
           + ("Dice = HECKTOR 2026 leaderboard Dice (mean per-patient Dice over all patients of the center; absent in "
              "GT and prediction = 1, false positive on absent GT = 0; GT in the full 1 mm volume; used in the figure). "
              "(agg.) = aggregated Dice 2·ΣTP/Σ(GT+pred), full volume; (agg., crop) = aggregated with GT inside the "
              "model's 160x160x224 crop only. " if agg else
              "**Dice = mean per-case Dice over GT-present patients (predictions lack voxel counts; re-run "
              "evaluation for the official aggregated Dice).** ")
           + "Size-adjusted columns are per-case Dice over GT-present patients (not identical to the leaderboard Dice; use only to "
             "compare centers with each other). "
           + (f"**Not finished / excluded: {', '.join(missing)}.**\n\n" if missing else "")
           + f"95% bootstrap CIs ({args.n_boot}). C-index only with ≥ {args.min_events} relapses "
             f"(macro C-index over: {res.macro_cindex_centers.iloc[0]}). Size-adjusted Dice = OLS Dice ~ center + "
             f"log(GT volume), evaluated at the mean log volume (GTVp slope {adj_info['p'][0]:+.3f}/log-unit, "
             f"GTVn {adj_info['n'][0]:+.3f}). n train = training patients of that fold (validation excluded).\n\n")
    (HERE / "tables" / "loco_centers.md").write_text(hdr + "\n".join(md) + "\n")
    print(hdr + "\n".join(md))

    # ---- funnel plot (default) / forest plot (--forest)
    funnel_plot(res, d, centers, args, rng, agg)
    if not args.forest:
        return
    order = res[res.center.isin(centers)].sort_values("n", ascending=False).center.tolist()
    summ = ["MACRO (mean of centers)", "POOLED (all patients)"]
    ylist = order + [None] + summ
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.2, 0.2 * len(ylist) + 1.0), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, (k, lab) in zip(axes, METRICS):
        macro = res.loc[res.center == summ[0], k].iloc[0]
        ax.axvline(macro, color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
        for y, c in enumerate(ylist):
            if c is None:
                continue
            r = res[res.center == c].iloc[0]
            if np.isnan(r[k]):
                ax.text(macro, y, "n.e.", ha="center", va="center", fontsize=5.5, color=INK_MUTED)
                continue
            is_s = c in summ
            col = SUMM if is_s else POINT
            ax.plot([r[f"{k}_lo"], r[f"{k}_hi"]], [y, y], color=col, lw=1.0)
            ax.plot(r[k], y, "D" if is_s else "o", ms=4 if is_s else 3.6, color=col, mec="white", mew=0.6, zorder=3)
            if k in ("dice_p", "dice_n") and not is_s and not agg and not np.isnan(r.get(f"{k}_adj", np.nan)):
                ax.plot(r[f"{k}_adj"], y, "o", ms=3.6, mfc="none", mec=INK, mew=0.7, zorder=4)
        ax.set_title(lab, color=INK, pad=4)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, pad=1)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
    labels = []
    for c in ylist:
        if c is None:
            labels.append("")
        elif c in summ:
            labels.append(c.split(" ")[0].title() + (" (centers equal)" if c.startswith("MACRO") else " (all patients)"))
        else:
            r = res[res.center == c].iloc[0]
            labels.append(f"{c}  (n={r.n}, ev={r.events}, train={int(r.n_train)})")
    axes[0].set_yticks(range(len(ylist)), labels)
    axes[0].set_ylim(len(ylist) - 0.4, -0.8)
    for t, c in zip(axes[0].get_yticklabels(), ylist):
        if c in summ:
            t.set_fontweight("bold")
    note = (("Dice: HECKTOR 2026 leaderboard Dice (per-patient mean). " if agg else "Filled: observed; hollow: Dice adjusted for GT volume. ")
            + f"95% bootstrap CIs; diamonds: summaries; dashed: macro mean; n.e.: < {args.min_events} relapses.")
    if missing:
        note += f" Not finished: {', '.join(missing)}."
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=5.3, color=INK_MUTED)
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / "figures" / f"loco_centers.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", HERE / "figures" / "loco_centers.pdf/.png")


if __name__ == "__main__":
    main()
