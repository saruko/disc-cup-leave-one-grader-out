"""
plan4 論文用の図（Figure 1〜5）を results/*.csv から作る。
配色は Okabe–Ito。出力は paper/figures/ に PNG（600 dpi）と PDF。
実行（plan4 直下から）：python paper/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
MODEL_LABEL = {
    "unet_best": "U-Net", "nnunet": "nnU-Net", "retfound_frozen": "RETFound-Frozen",
    "retfound_lora": "RETFound-LoRA", "medsam2_auto": "MedSAM2-auto", "medsam2_oracle": "MedSAM2-oracle",
}
MODEL_COLOR = {
    "unet_best": OI["blue"], "nnunet": OI["vermillion"], "retfound_frozen": OI["green"],
    "retfound_lora": OI["purple"], "medsam2_auto": OI["orange"], "medsam2_oracle": OI["sky"],
}
DS_LABEL = {"chaksu": "Chákṣu", "refuge_test": "REFUGE test set", "papila": "PAPILA"}
SEED_COLOR = {20261129: OI["blue"], 20261130: OI["vermillion"], 20261131: OI["green"]}
MARGIN = 0.03

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def box(ax, xy, w, h, text, fc="white", ec="black", fs=5.6, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=0.7))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p0, p1, color="black"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=color))


# ---------------------------------------------------------------- Figure 1
def figure1() -> None:
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.4, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax in (axa, axb):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    axa.set_title("A  Data sets and images analysed", loc="left", fontsize=8, fontweight="bold")
    box(axa, (0.02, 0.80), 0.40, 0.14, "REFUGE training set\n400 images (Zeiss)\nmodel training", fc="#EEEEEE")
    box(axa, (0.02, 0.60), 0.40, 0.14, "REFUGE validation set\n400 images (Canon)\ncheckpoint selection", fc="#EEEEEE")
    box(axa, (0.52, 0.80), 0.46, 0.14, "Chákṣu: 1,345 images\nRemidio 1,074\nForus 126 · Bosch 145")
    box(axa, (0.52, 0.55), 0.46, 0.19,
        "Excluded 284 images\nmask-quality criteria 9\nduplicate images 7 (1 also quality)\nnear-identical grader pairs 269",
        fc="#FFF5E0")
    box(axa, (0.52, 0.36), 0.46, 0.13, "Analysed 1,061 images\nRemidio 797 (5 graders)\nForus 126 · Bosch 138 (4 graders)",
        fc="#E5F1F8", bold=False)
    arrow(axa, (0.75, 0.80), (0.75, 0.745))
    arrow(axa, (0.75, 0.55), (0.75, 0.49))
    box(axa, (0.02, 0.36), 0.40, 0.18, "REFUGE test set\n400 images (Canon, 7 graders)\nexcluded 2 near-identical pairs\nanalysed 398", fc="#E5F1F8")
    box(axa, (0.02, 0.10), 0.40, 0.18, "PAPILA\n488 images of 244 patients\n(Topcon, 2 graders)\nanalysed 488", fc="#E5F1F8")
    box(axa, (0.52, 0.10), 0.46, 0.18,
        "Evaluation only\nprimary: Chákṣu\nsecondary: REFUGE test set, PAPILA\nnone used for training or tuning", fc="white")

    axb.set_title("B  Comparisons against the graders", loc="left", fontsize=8, fontweight="bold")
    axb.text(0.02, 0.90, "Conventional comparison", fontsize=7.5, fontweight="bold")
    box(axb, (0.02, 0.70), 0.42, 0.14, "model vs consensus of\nall graders  $C_{\\mathrm{all}}$")
    box(axb, (0.54, 0.70), 0.44, 0.14, "graders vs each other\n(all pairs)")
    axb.text(0.02, 0.58, "Leave-one-grader-out (LOGO)", fontsize=7.5, fontweight="bold")
    box(axb, (0.30, 0.38), 0.40, 0.14, "consensus of the other\ngraders  $C_{-g}$", fc="#E5F1F8")
    box(axb, (0.02, 0.10), 0.40, 0.14, "left-out grader g", fc="white")
    box(axb, (0.58, 0.10), 0.40, 0.14, "model M", fc="white")
    arrow(axb, (0.22, 0.24), (0.38, 0.38))
    arrow(axb, (0.78, 0.24), (0.62, 0.38))
    axb.text(0.02, 0.33, "human LoA$_g$", fontsize=6.5, color=OI["blue"])
    axb.text(0.76, 0.33, "model LoA$_g$", fontsize=6.5, color=OI["vermillion"])
    axb.text(0.02, 0.01, "Each grader and the model are compared with the same $C_{-g}$;\nthe medians over g give the human and model LoA.",
             fontsize=6.3)
    save(fig, "Figure1")


# ---------------------------------------------------------------- Figure 2
def figure2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)
    for ax, ds, tag in zip(axes, ["chaksu", "refuge_test"], ["A", "B"]):
        d = pd.read_csv(RES / f"h3a_epochs_{ds}.csv")
        off = d[~d.in_plateau]
        ax.scatter(off.dice_mean, off.loa_abs95, s=6, color="#BBBBBB", lw=0, label="outside plateau")
        for seed, g in d[d.in_plateau].groupby("seed"):
            c = SEED_COLOR[seed]
            ax.scatter(g.dice_mean, g.loa_abs95, s=10, color=c, lw=0, alpha=0.85, label=f"seed {seed}")
        for seed, g in d.groupby("seed"):
            c = SEED_COLOR[seed]
            e = g[g.is_e_dice]
            ax.scatter(e.dice_mean, e.loa_abs95, marker="*", s=70, facecolor=c, edgecolor="black", lw=0.5, zorder=4)
            e = g[g.is_e_loa]
            ax.scatter(e.dice_mean, e.loa_abs95, marker="D", s=26, facecolor="white", edgecolor=c, lw=1.1, zorder=4)
        pl = d[d.in_plateau | d.is_e_dice | d.is_e_loa]
        ax.set_xlim(pl.dice_mean.min() - 0.006, d.dice_mean.max() + 0.004)
        ax.set_ylim(pl.loa_abs95.min() - 0.01, pl.loa_abs95.max() + 0.01)
        ax.set_xlabel("Mean Dice, all-grader consensus")
        ax.set_ylabel("vCDR LoA, leave-one-grader-out")
        ax.set_title(f"{tag}  {DS_LABEL[ds]}", loc="left", fontsize=8, fontweight="bold")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=SEED_COLOR[s], label=f"plateau, seed {i + 1}")
         for i, s in enumerate(SEED_COLOR)]
    h += [plt.Line2D([], [], ls="", marker="*", ms=8, mfc="white", mec="black", label="selected by validation Dice"),
          plt.Line2D([], [], ls="", marker="D", ms=5, mfc="white", mec="black", label="lowest LoA on plateau")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=6.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "Figure2")


# ---------------------------------------------------------------- Figure 3
def figure3() -> None:
    order = ["unet_best", "nnunet", "retfound_frozen", "retfound_lora"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    for ax, ds, tag in zip(axes, ["chaksu", "refuge_test", "papila"], ["A", "B", "C"]):
        d = pd.read_csv(RES / f"h3b_logo_shift_{ds}.csv").set_index("model").loc[order]
        y = np.arange(len(order))[::-1]
        for yi, (m, r) in zip(y, d.iterrows()):
            c = MODEL_COLOR[m]
            ax.plot([r.ratio_naive, r.ratio_logo], [yi, yi], color=c, lw=1)
            ax.scatter(r.ratio_naive, yi, s=22, facecolor="white", edgecolor=c, lw=1, zorder=3)
            ax.scatter(r.ratio_logo, yi, s=22, color=c, zorder=3)
            ax.annotate(f"{r['pct_change']:+.1f}%", (max(r.ratio_naive, r.ratio_logo), yi), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=6.5)
        ax.axvline(1, color="#999999", lw=0.6, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([MODEL_LABEL[m] for m in order] if tag == "A" else [])
        lo, hi = d[["ratio_naive", "ratio_logo"]].min().min(), d[["ratio_naive", "ratio_logo"]].max().max()
        ax.set_xlim(min(0.5, lo - 0.1) if ds != "papila" else lo - 0.3, hi + (0.35 if ds != "papila" else 0.9))
        ax.set_xlabel("Model LoA / human LoA")
        ax.set_title(f"{tag}  {DS_LABEL[ds]}", loc="left", fontsize=8, fontweight="bold")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="black", label="conventional comparison"),
         plt.Line2D([], [], ls="", marker="o", ms=4, color="black", label="leave-one-grader-out")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05), fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "Figure3")


# ---------------------------------------------------------------- Figure 4
def figure4() -> None:
    models = ["nnunet", "retfound_frozen", "retfound_lora"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    panels = [("chaksu", ["Remidio", "Forus", "Bosch"]), ("refuge_test", ["ALL"]), ("papila", ["ALL"])]
    for ax, (ds, scopes), tag in zip(axes, panels, ["A", "B", "C"]):
        d = pd.read_csv(RES / f"h3c_noninferiority_{ds}.csv")
        rows, labels = [], []
        for sc in scopes:
            for m in models:
                r = d[(d.model == m) & (d.scope == sc)].iloc[0]
                rows.append((m, r.loa_diff, r.loa_diff_ci_low, r.loa_diff_ci_high))
                labels.append(f"{sc}  {MODEL_LABEL[m]}" if sc != "ALL" else MODEL_LABEL[m])
        y = np.arange(len(rows))[::-1]
        for yi, (m, est, lo, hi) in zip(y, rows):
            ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", ms=3.5, color=MODEL_COLOR[m], elinewidth=0.9, capsize=1.5)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.axvline(MARGIN, color="black", lw=0.7, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel("LoA difference, model − human")
        ax.set_title(f"{tag}  {DS_LABEL[ds]}", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout()
    save(fig, "Figure4")


# ---------------------------------------------------------------- Figure 5
def figure5() -> None:
    models = ["nnunet", "retfound_frozen", "retfound_lora"]
    metrics = [("hard_extreme_disc_loa", "Extreme disc size,\nLoA difference"),
               ("threshold_disagreement_0.6", "Disagreement at\nvCDR 0.6"),
               ("threshold_disagreement_0.7", "Disagreement at\nvCDR 0.7")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, ds, tag in zip(axes, ["chaksu", "refuge_test", "papila"], ["A", "B", "C"]):
        d = pd.read_csv(RES / f"h3d_hard_and_threshold_{ds}.csv")
        yticks, ylabels, yi = [], [], 0
        for mk, ml in metrics[::-1]:
            for m in models[::-1]:
                r = d[(d.model == m) & (d.metric == mk)].iloc[0]
                sig = bool(r.reject_holm)
                ax.errorbar(r.diff_point, yi, xerr=[[r.diff_point - r.ci_low], [r.ci_high - r.diff_point]], fmt="o",
                            ms=3.5, mfc=MODEL_COLOR[m] if sig else "white", mec=MODEL_COLOR[m], color=MODEL_COLOR[m],
                            elinewidth=0.9, capsize=1.5)
                yi += 1
            yticks.append(yi - 2)
            ylabels.append(ml)
            yi += 0.8
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=6.5)
        ax.set_xlabel("Difference, model − human")
        ax.set_title(f"{tag}  {DS_LABEL[ds]}", loc="left", fontsize=8, fontweight="bold")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=MODEL_COLOR[m], label=MODEL_LABEL[m]) for m in models]
    h += [plt.Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="black", label="not significant after Holm")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "Figure5")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    print("saved to", OUT)
