"""
事後解析：H3a の結論が、頭打ちの幅と基準のチェックポイントの選び方に左右されるかを調べる（学習・推論なし）。

- val_dice：主解析と同じく、検証用 Dice で選んだエポックを基準にし、頭打ちの幅だけを 0.01・0.005 に狭める。
- best_test_dice：評価用データの平均 Dice が最大のエポックを基準にする（幅 0.02・0.01・0.005）。
  評価用データを見て選ぶので、実際の選択の方法にはならない。
計算は p4_stats.analyze_h3a をそのまま使い、頭打ちの幅だけを差し替える。

使い方（plan4/src で）：python posthoc_h3a_plateau_sensitivity.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import p4_stats
from p4_config import RESULTS_DIR

DATASETS = ("chaksu", "refuge_test")
CONDITIONS = (("val_dice", 0.01), ("val_dice", 0.005),
              ("best_test_dice", 0.02), ("best_test_dice", 0.01), ("best_test_dice", 0.005))


def run_one(ds: str, ref_mode: str, tol: float) -> pd.DataFrame:
    df = pd.read_csv(RESULTS_DIR / f"h3a_per_image_{ds}.csv", dtype={"image_id": str})
    df = p4_stats.apply_failure_rule(df.assign(_all=0), p4_stats.read_impute_value(), "impute", group_cols=("_all",))
    if ref_mode == "val_dice":
        ref = p4_stats.read_e_dice_by_seed(sorted(df["seed"].unique()))
    else:
        mean_dice = df.groupby(["seed", "epoch"])["dice_mean"].mean()
        ref = {int(s): int(d.idxmax()[1]) for s, d in mean_dice.groupby(level="seed")}
    p4_stats.H3A_DICE_PLATEAU_TOL = tol  # analyze_h3a はこの定数で頭打ちの範囲を決める
    res = p4_stats.analyze_h3a(df, ref)
    ep = res["epoch_table"]
    in_plateau = {f"seed{r.seed}": r.in_plateau for r in ep[ep["is_e_dice"]].itertuples()}
    out = res["summary"].drop(columns="n_seeds").rename(columns={"ep_best_dice_val": "ep_ref"})
    out.insert(1, "dataset", ds)
    out.insert(2, "ref_mode", ref_mode)
    out.insert(3, "tol", tol)
    out.insert(out.columns.get_loc("estimable"), "ref_in_plateau", out["scope"].map(in_plateau))
    return out


def build() -> pd.DataFrame:
    jobs = [(ds, mode, tol) for ds in DATASETS for mode, tol in CONDITIONS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        return pd.concat(pool.map(run_one, *zip(*jobs)), ignore_index=True)


if __name__ == "__main__":
    build().to_csv(RESULTS_DIR / "posthoc_h3a_plateau_sensitivity.csv", index=False)
