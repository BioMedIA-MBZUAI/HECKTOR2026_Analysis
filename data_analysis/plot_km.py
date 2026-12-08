#!/usr/bin/env python3
"""
Kaplan-Meier RFS curves by T and by N stage, recorded EHR vs regenerated labels (no model fitting).

Figure  : figures/km_tn_<split>{,_styled}.{pdf,png}   2 x 2 grid: rows T / N, columns EHR / regenerated
Table   : tables/km_stage_prognosis.csv     per split x source x stage-type:
          n, events, log-rank chi2 and p, Harrell C of the stage alone (ordinal), and 3-year RFS per stage
Cohort  : outcome available and both EHR and regenerated T/N present (same as the prognosis models).
T0 is merged into T1 ("T0-1"), as in the models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.compare import compare_survival
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator

from clinical_prep import make_y

HERE = Path(__file__).resolve().parent
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e3df"
# ordinal stage -> single-hue ramp, light (low stage) to dark (high stage); kept dark enough to read as lines
RAMP = ["#8fbcf2", "#3987e5", "#1d5aa6", "#0b2a52"]
LEVELS = {"T": ["T0-1", "T2", "T3", "T4"], "N": ["N0", "N1", "N2", "N3"]}
SOURCES = [("ehr", "Recorded (EHR)"), ("regen", "Regenerated")]
SPLIT_NAME = {"train": "Training", "val": "Validation", "test": "Test", "all": "All splits"}
YEAR = 365.25

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def stage(df, kind, source):
    s = df[f"{kind}_{source}"]
    return s.replace({"T0": "T0-1", "T1": "T0-1"}) if kind == "T" else s


def fmt_p(p):
    return "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"


def analyse(df, kind, source, horizon_y=3):
    st = stage(df, kind, source)
    y = make_y(df)
    lv = [l for l in LEVELS[kind] if (st == l).any()]
    groups = st.values
    chi2, p = compare_survival(y, groups) if len(lv) > 1 else (np.nan, np.nan)
    c = concordance_index_censored(y["event"], y["time"], st.map({l: i for i, l in enumerate(LEVELS[kind])}).values)[0]
    curves, rows = {}, []
    for l in lv:
        m = groups == l
        t, s_, ci = kaplan_meier_estimator(y["event"][m], y["time"][m], conf_type="log-log")
        curves[l] = (t, s_, ci)
        at = np.searchsorted(t, horizon_y * YEAR, side="right") - 1
        rows.append(dict(stage=l, n=int(m.sum()), events=int(y["event"][m].sum()),
                         rfs_3y=float(s_[at]) if at >= 0 else 1.0))
    return curves, rows, chi2, p, c


def figure(df, split, out_stem, max_years=6):
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.4), sharex=True, sharey=True, constrained_layout=True)
    for r, kind in enumerate("TN"):
        for c, (src, name) in enumerate(SOURCES):
            ax = axes[r, c]
            curves, rows, chi2, p, cidx = analyse(df, kind, src)
            for i, l in enumerate(LEVELS[kind]):
                if l not in curves:
                    continue
                t, s_, ci = curves[l]
                n = next(x["n"] for x in rows if x["stage"] == l)
                tt = np.r_[0, t] / YEAR
                ax.step(tt, np.r_[1, s_], where="post", color=RAMP[i], lw=1.4, label=f"{l} (n={n})")
                ax.fill_between(tt, np.r_[1, ci[0]], np.r_[1, ci[1]], step="post", color=RAMP[i], alpha=0.10, lw=0)
            ax.set_xlim(0, max_years)
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for k in ["top", "right"]:
                ax.spines[k].set_visible(False)
            ax.tick_params(length=2, pad=2)
            ax.set_title(f"{kind}-stage · {name}", loc="left", color=INK, pad=3)
            ax.text(0.98, 0.04, f"log-rank {fmt_p(p)}\nC (stage alone) = {cidx:.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6, color=INK_MUTED)
            ax.legend(loc="lower left", frameon=False, fontsize=6, handlelength=1.4, borderaxespad=0.2,
                      labelcolor=INK)
            if c == 0:
                ax.set_ylabel("Recurrence-free survival")
            if r == 1:
                ax.set_xlabel("Years")
    fig.suptitle(f"{SPLIT_NAME[split]} (n={len(df)}, {int(df.Relapse.sum())} events)", x=0.01, ha="left",
                 fontsize=7.5, color=INK)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print("wrote", f"{out_stem}.pdf/.png")


# ---- paper style (card layout, shared palette; same as the LOCO funnel and TN confusion figures)
FS = dict(ink="#1B2A41", muted="#667085", card="#F5F7FA", edge="#E1E6EE", gray="#9AA5B5")
TIERS = ["#2A9D8F", "#8AB17D", "#E9C46A", "#E76F51"]  # ordered tiers good -> bad = low -> high stage


def figure_styled(df, split, out_stem, max_years=6):
    """Same content as figure(), card layout: one rounded card per panel, ordinal stage colours = palette tiers."""
    fig = plt.figure(figsize=(5.4, 4.9))
    gs = fig.add_gridspec(2, 2, left=0.1, right=0.985, top=0.885, bottom=0.085, wspace=0.27, hspace=0.48)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
    for r, kind in enumerate("TN"):
        for c, (src, name) in enumerate(SOURCES):
            ax = axes[r, c]
            ax.set_facecolor(FS["card"])
            curves, rows, chi2, p, cidx = analyse(df, kind, src)
            for i, l in enumerate(LEVELS[kind]):
                if l not in curves:
                    continue
                t, s_, ci = curves[l]
                n = next(x["n"] for x in rows if x["stage"] == l)
                tt = np.r_[0, t] / YEAR
                ax.fill_between(tt, np.r_[1, ci[0]], np.r_[1, ci[1]], step="post", color=TIERS[i], alpha=0.12,
                                lw=0, zorder=1)
                ax.step(tt, np.r_[1, s_], where="post", color=TIERS[i], lw=1.5, label=f"{l} (n={n})", zorder=3)
            ax.set_xlim(0, max_years)
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", color="white", lw=0.9)
            ax.set_axisbelow(True)
            for k in ["top", "right"]:
                ax.spines[k].set_visible(False)
            for k in ["left", "bottom"]:
                ax.spines[k].set_color(FS["gray"])
            ax.tick_params(length=2, pad=2, colors=FS["muted"], labelsize=6.2)
            ax.set_title(f"$\\bf{{{'abcd'[2 * r + c]}}}$   {kind} stage · {name}", loc="left", color=FS["ink"],
                         fontsize=7.4, pad=5)
            ax.text(0.97, 0.05, f"log-rank {fmt_p(p)}\nC (stage alone) = {cidx:.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6, color=FS["muted"])
            ax.legend(loc="lower left", frameon=False, fontsize=6, handlelength=1.4, borderaxespad=0.4,
                      labelcolor=FS["ink"])
            ax.set_ylabel("Recurrence-free survival" if c == 0 else "", color=FS["ink"], fontsize=6.8)
            ax.set_xlabel("Years", color=FS["ink"], fontsize=6.8)
            if c == 1:
                ax.set_yticklabels([])
    for ax in axes.ravel():  # equal-sized cards with fixed margins for title, tick and axis labels
        b = ax.get_position()
        fig.patches.append(mpl.patches.FancyBboxPatch(
            (b.x0 - 0.075, b.y0 - 0.075), b.width + 0.085, b.height + 0.075 + 0.05,
            boxstyle="round,pad=0,rounding_size=0.015", transform=fig.transFigure, fc=FS["card"], ec=FS["edge"],
            lw=0.6, zorder=-10))
    fig.text(0.025, 0.975, f"{SPLIT_NAME[split]} set", ha="left", va="top", fontsize=7.6, color=FS["ink"],
             fontweight="bold")
    fig.text(0.025 + 0.0115 * (len(SPLIT_NAME[split]) + 5), 0.975,
             f"n = {len(df)} patients · {int(df.Relapse.sum())} relapses", ha="left", va="top", fontsize=6.8,
             color=FS["muted"])
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"{out_stem}.pdf/.png")


def _km_panel(ax, df, kind, src, max_years, fs=5.4):
    """One styled KM panel (curves, CI bands, legend, log-rank / C text) on a card-coloured axes."""
    ax.set_facecolor(FS["card"])
    curves, rows, chi2, p, cidx = analyse(df, kind, src)
    for i, l in enumerate(LEVELS[kind]):
        if l not in curves:
            continue
        t, s_, ci = curves[l]
        n = next(x["n"] for x in rows if x["stage"] == l)
        tt = np.r_[0, t] / YEAR
        ax.fill_between(tt, np.r_[1, ci[0]], np.r_[1, ci[1]], step="post", color=TIERS[i], alpha=0.12, lw=0,
                        zorder=1)
        ax.step(tt, np.r_[1, s_], where="post", color=TIERS[i], lw=1.3, label=f"{l} (n={n})", zorder=3)
    ax.set_xlim(0, max_years)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="white", lw=0.9)
    ax.set_axisbelow(True)
    for k in ["top", "right"]:
        ax.spines[k].set_visible(False)
    for k in ["left", "bottom"]:
        ax.spines[k].set_color(FS["gray"])
    ax.tick_params(length=2, pad=1.5, colors=FS["muted"], labelsize=5.6)
    # compact stats (p = log-rank, C = C-index of the stage alone; defined in the caption) so they clear the legend
    ax.text(0.97, 0.04, f"{fmt_p(p)}\nC = {cidx:.3f}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=fs, color=FS["muted"], linespacing=1.3)
    ax.legend(loc="lower left", frameon=False, fontsize=fs, handlelength=1.2, handletextpad=0.5,
              borderaxespad=0.3, labelspacing=0.3, labelcolor=FS["ink"])
    ax.set_xlabel("Years", color=FS["ink"], fontsize=6.2, labelpad=1.5)


def figure_styled_row(df, split, out_stem, max_years=6):
    """All four KM panels in one row: one card for T stage (a EHR, b regenerated), one for N stage (c, d)."""
    fig = plt.figure(figsize=(7.2, 2.25))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.2, 1, 1], left=0.075, right=0.99, top=0.7, bottom=0.2,
                          wspace=0.12)
    cols = {("T", 0): 0, ("T", 1): 1, ("N", 0): 3, ("N", 1): 4}
    axes = {}
    for kind in "TN":
        for c, (src, name) in enumerate(SOURCES):
            ax = fig.add_subplot(gs[0, cols[(kind, c)]])
            _km_panel(ax, df, kind, src, max_years)
            letter = "abcd"[2 * "TN".index(kind) + c]
            ax.set_title(f"$\\bf{{{letter}}}$   {name}", loc="left", color=FS["ink"], fontsize=6.6, pad=4)
            if c == 1:
                ax.set_yticklabels([])
            axes[(kind, c)] = ax
    for kind, title in (("T", "T stage"), ("N", "N stage")):  # one card per stage, spanning its two panels
        b0, b1 = axes[(kind, 0)].get_position(), axes[(kind, 1)].get_position()
        x0, x1, y0, y1 = b0.x0 - 0.04, b1.x1 + 0.012, b0.y0 - 0.15, b0.y1 + 0.19
        fig.patches.append(mpl.patches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure,
            fc=FS["card"], ec=FS["edge"], lw=0.6, zorder=-10))
        fig.text(x0 + 0.012, y1 - 0.035, title, ha="left", va="top", fontsize=7.6, color=FS["ink"],
                 fontweight="bold")
    fig.text(0.012, (axes[("T", 0)].get_position().y0 + axes[("T", 0)].get_position().y1) / 2,
             "Recurrence-free survival", rotation=90, ha="left", va="center", fontsize=6.4, color=FS["ink"])
    fig.text(0.0, 0.93, f"{SPLIT_NAME[split]} set", ha="left", va="bottom", fontsize=7.6, color=FS["ink"],
             fontweight="bold", transform=fig.transFigure)
    fig.text(0.075, 0.93, f"n = {len(df)} patients · {int(df.Relapse.sum())} relapses", ha="left",
             va="bottom", fontsize=6.6, color=FS["muted"], transform=fig.transFigure)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"{out_stem}.pdf/.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(HERE / "clinical_tnm_sources.csv"))
    ap.add_argument("--splits", nargs="+", default=["test", "train", "all"])
    args = ap.parse_args()
    df = pd.read_csv(args.table).set_index("PatientID")
    keep = df.outcome_ok.astype(bool)
    for s, _ in SOURCES:
        keep &= df[f"T_{s}"].notna() & df[f"N_{s}"].notna()
    df = df[keep]
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "tables").mkdir(exist_ok=True)
    out = []
    for split in args.splits + (["val"] if "val" not in args.splits else []):
        d = df if split == "all" else df[df.split == split]
        if split in args.splits:
            figure(d, split, HERE / "figures" / f"km_tn_{split}")
            figure_styled(d, split, HERE / "figures" / f"km_tn_{split}_styled")
            figure_styled_row(d, split, HERE / "figures" / f"km_tn_{split}_styled_row")
        for kind in "TN":
            for src, _ in SOURCES:
                _, rows, chi2, p, c = analyse(d, kind, src)
                for x in rows:
                    out.append(dict(split=split, stage_type=kind, source=src, logrank_chi2=chi2, logrank_p=p,
                                    c_stage_alone=c, **x))
    t = pd.DataFrame(out)
    t.to_csv(HERE / "tables" / "km_stage_prognosis.csv", index=False)
    summ = t.drop_duplicates(["split", "stage_type", "source"])[
        ["split", "stage_type", "source", "logrank_chi2", "logrank_p", "c_stage_alone"]]
    with pd.option_context("display.width", 200):
        print(summ.round(4).to_string(index=False))
    print("wrote", HERE / "tables" / "km_stage_prognosis.csv")


if __name__ == "__main__":
    main()
