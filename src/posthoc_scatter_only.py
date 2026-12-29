"""
事後解析：誤差を系統的なずれとばらつきに分け、ばらつき（差の標準偏差）だけで、非対称な比較から LOGO への比の変化を求める。
あわせて、REFUGE で食い違いが最も大きい2人（評価者1・7）を除いた外側の LoA とばらつきも求める。
結果を見た後に加えた解析であり、事前規定の指標は外側の LoA（|平均| + 1.96 SD）のままとする。

posthoc_human_as_ai.py が保存した、評価者の部分集合ごとの合議 vCDR を読む（学習・推論はしない）。
対象は評価者の人数がそろう Chákṣu Remidio（5人）と REFUGE 試験用データ（7人）。どちらも患者 ID がないため、画像単位で再抽出する。
使い方：PLAN4_DATA を設定し、plan4/src で python posthoc_scatter_only.py
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from p4_config import N_BOOT, RESULTS_DIR, SEED, data_paths
from p4_stats import apply_failure_rule, read_impute_value

MODELS = ("unet_best", "nnunet", "retfound_frozen", "retfound_lora")
SETS = {"chaksu_remidio": ("chaksu", {"all": (0, 1, 2, 3, 4)}),
        "refuge_test": ("refuge_test", {"all": (0, 1, 2, 3, 4, 5, 6), "without_1_7": (1, 2, 3, 4, 5)})}


def error(d: np.ndarray, w: np.ndarray, kind: str) -> np.ndarray:
    """差 d の外側の LoA（kind='loa'）またはばらつき 1.96 SD（kind='scatter'）。w の先頭行は点推定。"""
    n = d.size
    m = w @ d / n
    s = 1.96 * np.sqrt(np.maximum((w @ d**2 / n - m**2) * n / (n - 1), 0))
    return np.abs(m) + s if kind == "loa" else s


def main() -> None:
    rows = []
    for name, (ds, panels) in SETS.items():
        tab = pd.read_csv(data_paths()["processed"] / f"posthoc_subset_vcdr_{name}.csv", dtype={"image_id": str},
                          float_precision="round_trip").set_index("image_id")
        pr = pd.read_csv(RESULTS_DIR / f"per_image_metrics_{ds}.csv", dtype={"image_id": str})
        pr = apply_failure_rule(pr[pr.model.isin(MODELS)], impute_value=read_impute_value(), mode="impute")
        pred = {m: pr[pr.model == m].set_index("image_id").loc[tab.index, "vcdr_pred"].to_numpy() for m in MODELS}
        n = len(tab)
        w = np.vstack([np.ones(n), np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT)])

        def col(rule: str, s: tuple[int, ...]) -> np.ndarray:
            if rule == "mean_vcdr":
                return np.mean([col("majority", (i,)) for i in s], axis=0) if len(s) > 1 else tab[f"majority|{s[0]}"].to_numpy()
            return tab[f"{rule}|{'-'.join(map(str, s))}"].to_numpy()

        for (label, panel), rule, kind in itertools.product(panels.items(), ("majority", "staple", "mean_vcdr"), ("loa", "scatter")):
            one = {g: col("majority", (g,)) for g in panel}
            rest = {g: col(rule, tuple(x for x in panel if x != g)) for g in panel}
            pair = np.median([error(one[i] - one[j], w, kind) for i, j in itertools.combinations(panel, 2)], axis=0)
            human = np.median([error(one[g] - rest[g], w, kind) for g in panel], axis=0)
            for m in MODELS:
                asym = error(pred[m] - col(rule, panel), w, kind) / pair
                logo = np.median([error(pred[m] - rest[g], w, kind) for g in panel], axis=0) / human
                pct = (logo / asym - 1) * 100
                r = {"set": name, "panel": label, "n": n, "rule": rule, "measure": kind, "model": m}
                for k, x in (("ratio_asym", asym), ("ratio_logo", logo), ("pct_change", pct)):
                    r |= {k: x[0], f"{k}_ci_low": np.percentile(x[1:], 2.5), f"{k}_ci_high": np.percentile(x[1:], 97.5)}
                rows.append(r)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "posthoc_scatter_only.csv", index=False)


if __name__ == "__main__":
    main()
