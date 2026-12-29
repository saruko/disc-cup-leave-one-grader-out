"""
事後解析：評価者を AI に見立てた対照（human-as-AI control）。モデルの学習・推論はしない。

評価者 g を「AI」とみなし、残りの評価者だけを評価者団（panel）として、モデルと同じ2通りの方法で採点する。
  従来の比較：LoA(g, panel 全員の合議) / panel 内の評価者の組の LoA の中央値
              （評価者自身を含む全評価者の組を分母にした版も出す。主解析のモデルの比と同じ分母）
  LOGO      ：panel の各 h について LoA(g, C_{panel-h}) と LoA(h, C_{panel-h}) を求め、それぞれの中央値の比
人の誤差を人の誤差で割るので、偏りのない方法なら比は評価者全体で 1 前後になる。

評価者の部分集合すべての合議 vCDR を先に求め、panel の人数を変えた計算にも使う。
対象：REFUGE 試験用データ（7人、398枚）、Chákṣu Remidio（5人、797枚）。
Forus・Bosch は4人で、LOGO の合議が2人（厳密多数決では共通部分）になるため対象外。
使い方：PLAN4_DATA を設定し、plan4/src で python posthoc_human_as_ai.py
"""
from __future__ import annotations

import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from p4_config import N_BOOT, RESULTS_DIR, SEED, data_paths
from p4_data import load_rater_disc_cup
from p4_metrics import clean_disc_cup, compute_vcdr
from p4_predict import load_records
from p4_stats import apply_failure_rule, read_impute_value

MODELS = ("unet_best", "nnunet", "retfound_frozen", "retfound_lora")
SETS = {"refuge_test": ("refuge_test", None), "chaksu_remidio": ("chaksu", "Remidio")}
WORKERS = 8


def staple_lut(code_counts: np.ndarray, members: list[int], max_iter: int = 50, tol: float = 1e-5) -> np.ndarray:
    """
    p4_metrics.staple_fusion と同じ EM を、画素ではなく投票パターンごとに計算する（同じパターンの画素は W が同じ）。
    戻り値：投票パターン（全評価者のビット列）→ 前景か の表。
    """
    codes = np.arange(code_counts.size)
    D = np.stack([(codes >> j) & 1 for j in members]).astype(bool)
    N, R, eps = code_counts.sum(), len(members), 1e-7
    g = float(np.clip((D * code_counts).sum() / (R * N), 1e-4, 1 - 1e-4))
    p, q = np.full(R, 0.9), np.full(R, 0.9)
    for _ in range(max_iter):
        la = np.log(g) + np.where(D, np.log(p)[:, None], np.log(1 - p)[:, None]).sum(0)
        lb = np.log(1 - g) + np.where(D, np.log(1 - q)[:, None], np.log(q)[:, None]).sum(0)
        W = 1 / (1 + np.exp(np.clip(lb - la, -50, 50)))
        sw = float((W * code_counts).sum())
        pn = np.clip((D * W * code_counts).sum(1) / max(sw, eps), eps, 1 - eps)
        qn = np.clip((~D * (1 - W) * code_counts).sum(1) / max(N - sw, eps), eps, 1 - eps)
        delta = max(np.abs(pn - p).max(), np.abs(qn - q).max())
        p, q = pn, qn
        if delta < tol:
            break
    return W >= 0.5


def subset_vcdrs(rec) -> tuple[str, dict]:
    graders = sorted(rec.rater_masks)
    masks = [load_rater_disc_cup(*rec.rater_masks[g]) for g in graders]
    union = np.logical_or.reduce([d | c for d, c in masks])
    ys, xs = np.nonzero(union)
    box = np.s_[max(0, ys.min() - 2): ys.max() + 3, max(0, xs.min() - 2): xs.max() + 3]
    n_out = union.size - union[box].size
    codes = [sum(m[k][box].astype(np.int64) << j for j, m in enumerate(masks)) for k in (0, 1)]
    counts = [np.bincount(c.ravel(), minlength=2 ** len(graders)) for c in codes]
    for c in counts:
        c[0] += n_out  # 切り出しの外はすべて背景
    votes = np.arange(2 ** len(graders))
    out = {}
    for r in range(1, len(graders) + 1):
        for sub in itertools.combinations(range(len(graders)), r):
            if r == 1:
                v = compute_vcdr(*masks[sub[0]])
                out[("majority", sub)] = out[("staple", sub)] = v
                continue
            maj = 2 * sum((votes >> j) & 1 for j in sub) > r
            out[("majority", sub)] = compute_vcdr(*clean_disc_cup(maj[codes[0]], maj[codes[1]]))
            luts = [staple_lut(c, list(sub)) for c in counts]
            out[("staple", sub)] = compute_vcdr(*clean_disc_cup(luts[0][codes[0]], luts[1][codes[1]]))
    return rec.image_id, out


def loa_boot(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """d: (n, k) の差、w: (B, n) の再抽出の回数。戻り値 (B, k) の |平均| + 1.96 SD（ddof=1）。"""
    n = d.shape[0]
    m = w @ d / n
    var = (w @ d**2 / n - m**2) * n / (n - 1)
    return np.abs(m) + 1.96 * np.sqrt(np.maximum(var, 0))


class Table:
    def __init__(self, vals: dict, w: np.ndarray):
        self.v, self.w, self.cache = vals, w, {}

    def loa(self, a, b) -> np.ndarray:
        key = (a, b)
        if key not in self.cache:
            self.cache[key] = loa_boot((self.v[a] - self.v[b])[:, None], self.w)[:, 0]
        return self.cache[key]


def ratios(t: Table, rule: str, ai, panel: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """ai（評価者またはモデル）を panel に対して採点した (従来の比, LOGO 比)。各要素の先頭は点推定。"""
    pair = np.median([t.loa(("majority", (i,)), ("majority", (j,))) for i, j in itertools.combinations(panel, 2)], axis=0)
    conv = t.loa(ai, (rule, panel)) / pair
    m, h = [], []
    for g in panel:
        ref = (rule, tuple(x for x in panel if x != g))
        m.append(t.loa(ai, ref))
        h.append(t.loa(("majority", (g,)), ref))
    return conv, np.median(m, axis=0) / np.median(h, axis=0)


def summarise(x: np.ndarray) -> dict:
    return {"estimate": x[0], "ci_low": np.percentile(x[1:], 2.5), "ci_high": np.percentile(x[1:], 97.5)}


def main() -> None:
    paths, rows, per = data_paths(), [], []
    for name, (ds, device) in SETS.items():
        t0 = time.time()
        recs = [r for r in load_records(ds, paths) if device is None or r.device == device]
        graders = sorted(recs[0].rater_masks)
        assert all(sorted(r.rater_masks) == graders for r in recs)
        G = len(graders)
        ids = [r.image_id for r in recs]
        # 部分集合ごとの合議 vCDR は計算に数分かかるので PLAN4_DATA に保存し、次からはそれを読む（下で既存の表と照合する）
        cache = paths["processed"] / f"posthoc_subset_vcdr_{name}.csv"
        if not cache.exists():
            with ProcessPoolExecutor(WORKERS) as pool:
                res = list(pool.map(subset_vcdrs, recs, chunksize=4))
            assert [i for i, _ in res] == ids
            pd.DataFrame([{f"{r}|{'-'.join(map(str, s))}": v for (r, s), v in o.items()} for _, o in res],
                         index=pd.Index(ids, name="image_id")).to_csv(cache)
        tab = pd.read_csv(cache, dtype={"image_id": str}, float_precision="round_trip").set_index("image_id").loc[ids]
        vals = {(c.split("|")[0], tuple(map(int, c.split("|")[1].split("-")))): tab[c].to_numpy() for c in tab}
        # 既存の表（主解析と STAPLE）と一致することを確かめる
        for rule, suf in (("majority", ""), ("staple", "_staple")):
            old = pd.read_csv(RESULTS_DIR / f"rater_vcdr_{ds}{suf}.csv", dtype={"image_id": str}).set_index("image_id").loc[ids]
            chk = [np.abs(vals[(rule, tuple(range(G)))] - old["consensus_vcdr"]).max()]
            for j, g in enumerate(graders):
                chk.append(np.abs(vals[("majority", (j,))] - old[f"vcdr_{g}"]).max())
                chk.append(np.abs(vals[(rule, tuple(x for x in range(G) if x != j))] - old[f"vcdr_logo_{g}"]).max())
            print(f"[check] {name} {rule}: 既存の表との最大差 {max(chk):.2e}")
            assert max(chk) < 1e-9
        pr = pd.read_csv(RESULTS_DIR / f"per_image_metrics_{ds}.csv", dtype={"image_id": str})
        pr = apply_failure_rule(pr[pr.model.isin(MODELS)], impute_value=read_impute_value(), mode="impute")
        for m in MODELS:
            vals[m] = pr[pr.model == m].set_index("image_id").loc[ids, "vcdr_pred"].to_numpy()
        n = len(ids)
        rng = np.random.default_rng(SEED)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)])
        t = Table(vals, w)
        print(f"[time] {name}: 合議 {time.time() - t0:.0f} 秒", flush=True)
        for rule in ("majority", "staple"):
            # 主解析と同じ分母（全評価者の組）を使った版：median_g LoA(g, C_{-g}) / 全評価者の組の LoA の中央値
            pair_all = np.median([t.loa(("majority", (i,)), ("majority", (j,))) for i, j in itertools.combinations(range(G), 2)], axis=0)
            hum_logo = np.median([t.loa(("majority", (g,)), (rule, tuple(x for x in range(G) if x != g))) for g in range(G)], axis=0)
            for q, x in (("pairwise_loa", pair_all), ("grader_vs_rest_loa", hum_logo), ("grader_vs_rest_over_pairwise", hum_logo / pair_all)):
                rows.append({"set": name, "n": n, "rule": rule, "panel_size": G - 1, "scored": q, "summary": "median_all_pairs", "method": "", **summarise(x)})
            for size in range(3, G + 1):
                hum, mod = [], {m: [] for m in MODELS}
                for panel in itertools.combinations(range(G), size):
                    for m in MODELS:
                        mod[m].append(ratios(t, rule, m, panel))
                    for g in set(range(G)) - set(panel):
                        r = ratios(t, rule, ("majority", (g,)), panel)
                        hum.append((g, *r))
                        if size == G - 1:
                            per.append({"set": name, "rule": rule, "grader": graders[g], "ratio_conventional": r[0][0], "ratio_logo": r[1][0]})
                items = [(m, v) for m, v in mod.items()] + ([("human_as_ai", None)] if hum else [])
                for who, v in items:
                    if who == "human_as_ai":
                        # 評価者ごとに panel の選び方で平均し、評価者にわたり幾何平均（最初に決めた要約）と中央値をとる
                        by_g = [np.array([np.mean([h[k] for h in hum if h[0] == g], axis=0) for g in range(G)]) for k in (1, 2)]
                        out = {"geometric_mean": [np.exp(np.log(x).mean(0)) for x in by_g], "median": [np.median(x, axis=0) for x in by_g]}
                    else:
                        out = {"mean_over_panels": [np.mean([x[k] for x in v], axis=0) for k in (0, 1)]}
                    for summ, lg in out.items():
                        for meth, x in zip(("conventional", "logo"), lg):
                            rows.append({"set": name, "n": n, "rule": rule, "panel_size": size, "scored": who, "summary": summ, "method": meth, **summarise(x)})
        print(f"[time] {name}: 全体 {time.time() - t0:.0f} 秒", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "posthoc_human_as_ai.csv", index=False)
    pd.DataFrame(per).to_csv(RESULTS_DIR / "posthoc_human_as_ai_per_grader.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
