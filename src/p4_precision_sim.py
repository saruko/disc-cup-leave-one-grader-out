"""
固定前の精度・検出力の見積もり（小さなシミュレーション、実データは使わない）。
- H3c：Remidio（797枚・評価者5人）、Forus（126枚・4人）、Bosch（138枚・4人）で、
  LOGO の LoA 差（モデル − 人）と LoA 比の 95% ブートストラップ CI の半幅を計算する。
  仮定：真の vCDR ~ N(0.5, 0.12)（0.1〜0.95 に制限）、評価者とモデルの誤差は独立な正規分布で同じ SD、
  C_{-g} は vCDR の水準で残りの評価者の平均とみなす。
- H3a（--h3a）：頭打ち区間のチェックポイントで、e_Dice の誤差 SD を他の k 倍にしたときの判定の割合
  （surrogate / not_surrogate / inconclusive）を計算する。k=1 は「代替指標になる」の真の状態。
  予測誤差はチェックポイント間で共有する成分と個別の成分からなる（相関の強いチェックポイントを模す）。
"""
from __future__ import annotations

import argparse

import numpy as np

import pandas as pd

from p4_metrics import compute_logo_summary
from p4_stats import analyze_h3a, bootstrap_ci

SCENARIOS = (("Remidio", 797, 5), ("Forus", 126, 4), ("Bosch", 138, 4))


def simulate_half_widths(n: int, n_raters: int, sd: float, n_sims: int, n_boot: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    hw_diff, hw_ratio = [], []
    for k in range(n_sims):
        truth = np.clip(rng.normal(0.5, 0.12, size=n), 0.1, 0.95)
        raters = {f"G{j}": truth + rng.normal(0, sd, size=n) for j in range(n_raters)}
        leftout = {g: np.mean([v for h, v in raters.items() if h != g], axis=0) for g in raters}
        model = truth + rng.normal(0, sd, size=n)

        def stat(key):
            return lambda ix: compute_logo_summary(
                model[ix], {g: v[ix] for g, v in raters.items()}, {g: v[ix] for g, v in leftout.items()}
            )[key]

        d = bootstrap_ci(stat("loa_diff"), n, n_boot=n_boot, seed=seed + k)
        r = bootstrap_ci(stat("ratio_logo"), n, n_boot=n_boot, seed=seed + k)
        hw_diff.append(0.5 * (d["ci_high"] - d["ci_low"]))
        hw_ratio.append(0.5 * (r["ci_high"] - r["ci_low"]))
    return {"half_width_loa_diff": float(np.mean(hw_diff)), "half_width_ratio": float(np.mean(hw_ratio))}


def simulate_h3a_outcomes(
    n: int,
    n_raters: int,
    k_err: float,
    n_sims: int,
    n_boot: int,
    seed: int,
    n_epochs: int = 10,
    rater_sd: float = 0.06,
    shared_sd: float = 0.05,
    epoch_sd: float = 0.02,
) -> dict[str, float]:
    """
    H3a の判定の割合。e_Dice（先頭エポック）の予測誤差だけを k_err 倍にする。
    Dice は全エポックで頭打ち区間に入るようにし、e_Dice は固定する。
    true_rel_approx：誤差を正規分布とみなしたときの母集団の Δrel の近似値。
    """
    rng = np.random.default_rng(seed)
    counts = {"surrogate": 0, "not_surrogate": 0, "inconclusive": 0}
    for s in range(n_sims):
        truth = np.clip(rng.normal(0.5, 0.12, size=n), 0.1, 0.95)
        raters = np.stack([truth + rng.normal(0, rater_sd, size=n) for _ in range(n_raters)], axis=1)
        logo = {f"vcdr_logo_G{g}": np.delete(raters, g, axis=1).mean(axis=1) for g in range(n_raters)}
        shared = rng.normal(0, shared_sd, size=n)
        rows = []
        for ep in range(1, n_epochs + 1):
            err = shared + rng.normal(0, epoch_sd, size=n)
            pred = truth + (k_err if ep == 1 else 1.0) * err
            rows.append(
                pd.DataFrame(
                    {
                        "seed": 1,
                        "epoch": ep,
                        "image_id": np.arange(n),
                        "patient_id": "",
                        "dice_mean": 0.90 + rng.normal(0, 0.002, size=n),
                        "vcdr_pred": pred,
                        "vcdr_ref": truth,
                        **logo,
                    }
                )
            )
        out = analyze_h3a(pd.concat(rows, ignore_index=True), {1: 1}, n_boot=n_boot, seed=seed + s)
        counts[out["summary"].iloc[0]["h3a_outcome"]] += 1
    ref_var = rater_sd**2 / (n_raters - 1)
    model_var = shared_sd**2 + epoch_sd**2
    true_rel = float(np.sqrt((k_err**2 * model_var + ref_var) / (model_var + ref_var)) - 1.0)
    return {"true_rel_approx": true_rel, **{k: v / n_sims for k, v in counts.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sds", type=float, nargs="+", default=[0.04, 0.06, 0.08])
    ap.add_argument("--n-sims", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--h3a", action="store_true", help="H3a の判定の割合を計算する")
    ap.add_argument("--k-errs", type=float, nargs="+", default=[1.0, 1.2, 1.4])
    args = ap.parse_args()
    if args.h3a:
        print("n,n_raters,k_err,true_rel_approx,surrogate,not_surrogate,inconclusive")
        for n, nr in ((1061, 5), (398, 7)):
            for k in args.k_errs:
                r = simulate_h3a_outcomes(n, nr, k, args.n_sims, args.n_boot, args.seed)
                print(f"{n},{nr},{k:.2f},{r['true_rel_approx']:.3f},{r['surrogate']:.2f},"
                      f"{r['not_surrogate']:.2f},{r['inconclusive']:.2f}")
        return
    print("device,n,n_raters,rater_sd,half_width_loa_diff,half_width_ratio")
    for dev, n, nr in SCENARIOS:
        for sd in args.sds:
            res = simulate_half_widths(n, nr, sd, args.n_sims, args.n_boot, args.seed)
            print(f"{dev},{n},{nr},{sd:.2f},{res['half_width_loa_diff']:.4f},{res['half_width_ratio']:.3f}")


if __name__ == "__main__":
    main()
