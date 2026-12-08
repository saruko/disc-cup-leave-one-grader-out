"""
論文掲載品質の図表（Fig 1〜5）を生成するスクリプト。
results/*.csv を読み込み、figures/*.png (300 dpi) へ保存する。
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p4_config import FIGURES_DIR, H3C_NONINF_MARGIN, H3E_BIAS_THRESHOLD, RESULTS_DIR


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def plot_fig1_h3a(ds: str) -> None:
    p = RESULTS_DIR / f"h3a_epochs_{ds}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    sc = ax.scatter(df["dice_mean"], df["loa_abs95"], c=df["epoch"], cmap="viridis", s=45, edgecolor="k", linewidth=0.4)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Epoch")
    ax.set_xlabel("Mean Dice (Disc & Cup)")
    ax.set_ylabel("vCDR 95% LoA (|bias| + 1.96 SD)")
    ax.set_title(f"H3a: Dice vs. vCDR LoA across U-Net Checkpoints ({ds})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig1_h3a_dice_vs_loa_{ds}.png", dpi=300)
    plt.close(fig)


def plot_fig2_h3b(ds: str) -> None:
    p = RESULTS_DIR / f"h3b_logo_shift_{ds}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(x - w / 2, df["ratio_naive"], w, label="Naive (vs. All-Rater Consensus)", color="#4C72B0")
    ax.bar(x + w / 2, df["ratio_logo"], w, label="Leave-One-Grader-Out (LOGO)", color="#DD8452")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylabel("Model LoA / Human LoA")
    ax.set_title(f"H3b: Naive Consensus vs. LOGO Error Ratio ({ds})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig2_h3b_naive_vs_logo_{ds}.png", dpi=300)
    plt.close(fig)


def plot_fig3_h3c(ds: str) -> None:
    p = RESULTS_DIR / f"h3c_noninferiority_{ds}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df["scope"] != "ALL"].reset_index(drop=True)
    if df.empty:
        return
    y = np.arange(len(df))
    labels = [f"{r.model} ({r.scope})" for r in df.itertuples()]
    fig, ax = plt.subplots(figsize=(7.2, max(4.0, 0.38 * len(df))))
    ax.errorbar(
        df["loa_diff"],
        y,
        xerr=[df["loa_diff"] - df["loa_diff_ci_low"], df["loa_diff_ci_high"] - df["loa_diff"]],
        fmt="o",
        color="#2A6F97",
        capsize=3,
    )
    ax.axvline(0.0, color="black", linestyle="-", linewidth=0.8)
    ax.axvline(H3C_NONINF_MARGIN, color="#C44E52", linestyle="--", linewidth=1.2, label="+0.03 Non-inferiority Margin")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("LOGO LoA Difference (Model − Human Median)")
    ax.set_title(f"H3c: Device-Stratified Non-Inferiority ({ds})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig3_h3c_device_noninf_{ds}.png", dpi=300)
    plt.close(fig)


def plot_fig4_h3d(ds: str) -> None:
    p = RESULTS_DIR / f"h3d_hard_and_threshold_{ds}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    y = np.arange(len(df))
    labels = [f"{r.model} | {r.metric}" for r in df.itertuples()]
    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.35 * len(df))))
    ax.errorbar(
        df["diff_point"],
        y,
        xerr=[df["diff_point"] - df["ci_low"], df["ci_high"] - df["diff_point"]],
        fmt="s",
        color="#55A868",
        capsize=3,
    )
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Model − Human Difference (95% CI)")
    ax.set_title(f"H3d: Hard Cases (Top 10%) & Threshold Disagreement ({ds})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig4_h3d_hard_threshold_{ds}.png", dpi=300)
    plt.close(fig)


def plot_fig5_h3e(ds: str) -> None:
    p = RESULTS_DIR / f"h3e_medsam2_bias_{ds}.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.errorbar(
        x,
        df["bias"],
        yerr=[df["bias"] - df["bias_ci_low"], df["bias_ci_high"] - df["bias"]],
        fmt="o",
        color="#C44E52",
        capsize=4,
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(H3E_BIAS_THRESHOLD, color="gray", linestyle="--", label="Bias Threshold (−0.04)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("Mean vCDR Bias (MedSAM2 − Reference)")
    ax.set_title(f"H3e: MedSAM2 Systematic vCDR Bias ({ds})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig5_h3e_medsam2_ba_{ds}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="chaksu", choices=["chaksu", "refuge_test", "papila"])
    args = ap.parse_args()
    _setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_h3a(args.dataset)
    plot_fig2_h3b(args.dataset)
    plot_fig3_h3c(args.dataset)
    plot_fig4_h3d(args.dataset)
    plot_fig5_h3e(args.dataset)
    print(f"Figures saved -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
