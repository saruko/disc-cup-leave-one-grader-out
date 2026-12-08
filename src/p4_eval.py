"""
予測マスクと評価者別マスク・LOGO合議マスクから画像単位の評価CSVを生成する。
出力：
- results/rater_vcdr_{dataset}.csv：各画像の全評価者 vCDR、全合議 vCDR・面積・縦径、LOGO合議 vCDR（多数決 / STAPLE）
- results/per_image_metrics_{dataset}.csv：全モデル × 全画像の Dice_disc, Dice_cup, HD95（disc 縦径で正規化）, vCDR, 失敗フラグ
- results/refuge_train_mean_vcdr.json：モデル失敗例の補完値（REFUGE Training-400 融合マスクの平均 vCDR）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from PIL import Image

from p4_config import (
    CHAKSU_DROPPED_IMAGES,
    CHAKSU_DUPLICATE_IMAGES,
    CHAKSU_EXCLUDED_IMAGES,
    CHAKSU_EXCLUDED_IMAGES_BOSCH5,
    CHAKSU_NEAR_COPY_IMAGES,
    CHAKSU_NEAR_COPY_IMAGES_BOSCH5,
    CHAKSU_EXCLUDED_RATERS_BOSCH5,
    PER_GRADER_MODELS,
    RESULTS_DIR,
    data_paths,
    require_frozen_plan,
)
from p4_data import SampleRecord, check_rater_counts, load_rater_disc_cup, refuge_train_mean_vcdr, scan_chaksu
from p4_metrics import (
    clean_disc_cup,
    compute_dice,
    compute_hd95,
    compute_vcdr,
    enforce_cup_in_disc,
    leave_one_out_consensus,
    majority_fusion,
    staple_fusion,
    vertical_extent,
)
from p4_predict import check_prediction_files, load_records

# retfound_lora_orig は感度分析だけに使う（計画書 §9、2026-12-04）
MODELS = ("unet_best", "nnunet", "retfound_frozen", "retfound_lora", "retfound_lora_orig", "medsam2_auto", "medsam2_oracle")
IMPUTE_JSON = "refuge_train_mean_vcdr.json"
# 画像ごとの評価（元解像度の HD95 など）は CPU が律速なので、画像ごとに別プロセスで計算する。
# 結果は直列で計算した場合と同じ。行の順序も入力どおりに保つ。
EVAL_WORKERS = max(1, min(12, (os.cpu_count() or 1) - 4))


def get_impute_value(paths: dict, results_dir=RESULTS_DIR) -> float:
    """REFUGE Training-400 融合マスクの平均 vCDR を計算し JSON に保存する（既にあれば読む）。"""
    p = results_dir / IMPUTE_JSON
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8"))["mean_vcdr"])
    res = refuge_train_mean_vcdr(paths["processed"] / "refuge")
    results_dir.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res["mean_vcdr"]


def rater_row_for_record(
    rec: SampleRecord,
    loaded: dict[str, tuple[np.ndarray, np.ndarray]],
    fuse_fn,
    all_raters: list[str],
) -> tuple[dict, tuple[np.ndarray, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    1画像分の評価者 vCDR・全合議・LOGO 合議 C_{-g} を計算する。
    戻り値：(CSV 行, 全合議 (disc, cup), {g: C_{-g} (disc, cup)})。
    C_{-g} は人の比較とモデルの比較で共有する。
    """
    raters_here = sorted(loaded.keys())
    if len(raters_here) < 2:
        raise RuntimeError(f"{rec.image_id}: 評価者が {len(raters_here)} 人しかいません")
    all_d = fuse_fn([loaded[r][0] for r in raters_here])
    all_c = fuse_fn([loaded[r][1] for r in raters_here])
    all_d, all_c = clean_disc_cup(all_d, all_c)
    disc_h = vertical_extent(all_d)
    width = int(all_d.shape[1])

    row: dict = {
        "dataset": rec.dataset,
        "split": rec.split,
        "device": rec.device,
        "image_id": rec.image_id,
        "patient_id": rec.patient_id or "",
        "glaucoma_label": "" if rec.glaucoma_label is None else rec.glaucoma_label,
        "n_raters": len(raters_here),
        "consensus_disc_area": int(all_d.sum()),
        "consensus_disc_height": disc_h,
        "image_width": width,
        # 機種間で比べられるよう、disc の縦径を画像幅で割った値を乳頭サイズとする
        "disc_size_norm": disc_h / width,
        "consensus_vcdr": compute_vcdr(all_d, all_c),
    }

    logo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    vcdrs_here = []
    for r in all_raters:
        if r in loaded:
            v = compute_vcdr(*loaded[r])
            row[f"vcdr_{r}"] = v
            vcdrs_here.append(v)
            logo[r] = leave_one_out_consensus(loaded, r, fuse_fn)
            row[f"vcdr_logo_{r}"] = compute_vcdr(*logo[r])
        else:
            row[f"vcdr_{r}"] = float("nan")
            row[f"vcdr_logo_{r}"] = float("nan")

    row["rater_vcdr_sd"] = float(np.nanstd(vcdrs_here, ddof=1)) if len(vcdrs_here) >= 2 else float("nan")
    return row, (all_d, all_c), logo


def pred_metrics(pd: np.ndarray, pc: np.ndarray, td: np.ndarray, tc: np.ndarray, clean: bool = True) -> dict:
    """
    予測と基準の Dice・HD95（px と基準 disc 縦径で割った値）・vCDR・失敗フラグ。
    clean=True（主解析）：予測にも評価者マスクと同じ整形（穴埋めと最大の連結成分、計画書 §4.1）をかける。
    clean=False は感度分析（整形しない予測）。
    """
    raw_d, raw_c = enforce_cup_in_disc(pd, pc)
    pd, pc = clean_disc_cup(pd, pc) if clean else (raw_d, raw_c)
    # 整形で予測が変わったか（主解析で、モデル別・機種別の件数を報告する）
    changed = bool(clean and ((pd != raw_d).any() or (pc != raw_c).any()))
    dd = compute_dice(pd, td)
    dc = compute_dice(pc, tc)
    ref_h = vertical_extent(td)
    hd_d = compute_hd95(pd, td)
    hd_c = compute_hd95(pc, tc)
    v = compute_vcdr(pd, pc)
    return {
        "dice_disc": dd,
        "dice_cup": dc,
        "dice_mean": 0.5 * (dd + dc),
        "hd95_disc_px": hd_d,
        "hd95_cup_px": hd_c,
        "hd95_disc_norm": hd_d / ref_h,
        "hd95_cup_norm": hd_c / ref_h,
        "vcdr_pred": v,
        # disc が空で vCDR を計算できない予測は失敗（統計側で補完または除外する）
        "model_failed": bool(not np.isfinite(v)),
        "pred_changed_by_cleaning": changed,
    }


def _load_pred(pred_dir, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    pd = np.array(Image.open(pred_dir / f"{image_id}_disc.png")) > 127
    pc = np.array(Image.open(pred_dir / f"{image_id}_cup.png")) > 127
    return pd, pc


def write_rater_csv(rows: list[dict], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def write_bosch5_rater_table(paths: dict) -> None:
    """
    感度分析：Chákṣu Bosch に出どころを確かめられない Expert3 欄を加えた5人版の評価者表（多数決）。
    p4_stats.py が Bosch の H3c と、患者単位と画像単位の CI 幅の比だけに使う。モデルの予測は使わない。
    除く画像は、主解析の除外（品質基準・重複・写し）に、Expert3 欄の不備（CHAKSU_EXCLUDED_IMAGES_BOSCH5）と
    Expert3 欄の写し（CHAKSU_NEAR_COPY_IMAGES_BOSCH5）を加えたもの。
    """
    excl = set(CHAKSU_DROPPED_IMAGES) | set(CHAKSU_EXCLUDED_IMAGES_BOSCH5) | set(CHAKSU_NEAR_COPY_IMAGES_BOSCH5)
    recs = [
        r for r in scan_chaksu(paths["processed"] / "chaksu", excluded=CHAKSU_EXCLUDED_RATERS_BOSCH5,
                               excluded_images=excl)
        if r.device == "Bosch"
    ]
    bad = [r.image_id for r in recs if len(r.rater_masks) != 5]
    if not recs or bad:
        raise RuntimeError(f"Bosch 5人版の評価者数が 5 でない画像があります: {bad[:10]}")
    all_raters = sorted({r for rec in recs for r in rec.rater_masks})
    rows = []
    for rec in recs:
        loaded = {g: load_rater_disc_cup(dp, cp) for g, (dp, cp) in sorted(rec.rater_masks.items())}
        rows.append(rater_row_for_record(rec, loaded, majority_fusion, all_raters)[0])
    write_rater_csv(rows, RESULTS_DIR / "rater_vcdr_chaksu_bosch5.csv")


def write_near_copy_rater_table(paths: dict) -> None:
    """
    感度分析：写しの基準で除いた Chákṣu の画像（CHAKSU_NEAR_COPY_IMAGES）だけの評価者表（多数決）。
    p4_stats.py が、写しを含めたときに人の LoA がどれだけ小さく出るかを示すのに使う。モデルの予測は使わない。
    """
    excl = set(CHAKSU_EXCLUDED_IMAGES) | set(CHAKSU_DUPLICATE_IMAGES)
    recs = [r for r in scan_chaksu(paths["processed"] / "chaksu", excluded_images=excl)
            if r.image_id in CHAKSU_NEAR_COPY_IMAGES]
    if len(recs) != len(CHAKSU_NEAR_COPY_IMAGES):
        raise RuntimeError(f"写しの画像が {len(recs)} 枚しか見つかりません（一覧 {len(CHAKSU_NEAR_COPY_IMAGES)} 枚）")
    all_raters = sorted({r for rec in recs for r in rec.rater_masks})
    rows = []
    for rec in recs:
        loaded = {g: load_rater_disc_cup(dp, cp) for g, (dp, cp) in sorted(rec.rater_masks.items())}
        rows.append(rater_row_for_record(rec, loaded, majority_fusion, all_raters)[0])
    write_rater_csv(rows, RESULTS_DIR / "rater_vcdr_chaksu_nearcopy.csv")


def _eval_record(
    rec: SampleRecord, models_here: list[tuple[str, object, bool]], fuse_fn, all_raters: list[str], raw_pred: bool
) -> tuple[dict, dict[str, list[dict]]]:
    """1 画像分の評価者の行と、全モデルの予測の評価行（モデルごと）。"""
    loaded = {rname: load_rater_disc_cup(dp, cp) for rname, (dp, cp) in sorted(rec.rater_masks.items())}
    row, (cons_d, cons_c), logo = rater_row_for_record(rec, loaded, fuse_fn, all_raters)
    preds: dict[str, list[dict]] = {}
    for model, mdir, per_grader in models_here:
        base = {
            "dataset": rec.dataset,
            "device": rec.device,
            "image_id": rec.image_id,
            "patient_id": rec.patient_id or "",
            "model": model,
        }
        out = preds.setdefault(model, [])
        if per_grader:
            # オラクル枠は C_{-g} から作ったので、同じ C_{-g} と比べる
            for g in sorted(rec.rater_masks):
                pd, pc = _load_pred(mdir / g, rec.image_id)
                td, tc = logo[g]
                out.append({**base, "logo_grader": g, **pred_metrics(pd, pc, td, tc, clean=not raw_pred)})
        else:
            pd, pc = _load_pred(mdir, rec.image_id)
            out.append({**base, "logo_grader": "", **pred_metrics(pd, pc, cons_d, cons_c, clean=not raw_pred)})
    return row, preds


def evaluate_dataset(
    dataset: str, use_staple: bool = False, allow_unfrozen: bool = False, raw_pred: bool = False
) -> None:
    """
    raw_pred=True は感度分析：評価者マスクは主解析と同じく整形し、予測だけを整形しないで評価する（*_rawpred.csv）。
    """
    if use_staple and raw_pred:
        raise ValueError("--staple と --raw-pred は同時に指定できません")
    require_frozen_plan(allow_unfrozen=allow_unfrozen)
    paths = data_paths()
    recs = load_records(dataset, paths)
    check_rater_counts(recs)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    impute_value = get_impute_value(paths)
    print(f"[eval] 失敗例の補完値（REFUGE Training-400 平均 vCDR）= {impute_value:.4f}")

    fuse_fn = staple_fusion if use_staple else majority_fusion
    suffix = "_staple" if use_staple else ("_rawpred" if raw_pred else "")

    # 予測ファイルの欠落は評価の前に確かめて停止する。失敗は model_failed として残す
    models_here: list[tuple[str, object, bool]] = []
    for model in MODELS:
        mdir = paths["preds"] / dataset / model
        if not mdir.exists():
            print(f"[skip] 予測ディレクトリ未存在（モデル未実行）: {mdir}")
            continue
        per_grader = model in PER_GRADER_MODELS
        check_prediction_files(mdir, recs, per_grader=per_grader)
        models_here.append((model, mdir, per_grader))

    # 1 画像ずつ、評価者・合議・LOGO合議の vCDR と乳頭サイズを求め、続けて全モデルの予測を評価する。
    # 元解像度のマスクを全画像分保持すると Chákṣu では数十 GB を超えるため、マスクは画像ごとに捨てる。
    rater_rows: list[dict] = []
    pred_by_model: dict[str, list[dict]] = {m: [] for m, _, _ in models_here}
    all_raters = sorted({r for rec in recs for r in rec.rater_masks.keys()})

    work = partial(
        _eval_record, models_here=models_here, fuse_fn=fuse_fn, all_raters=all_raters, raw_pred=raw_pred
    )
    with ProcessPoolExecutor(max_workers=EVAL_WORKERS) as pool:
        for k, (row, preds) in enumerate(pool.map(work, recs), start=1):
            rater_rows.append(row)
            for model, rows in preds.items():
                pred_by_model[model].extend(rows)
            if k % 100 == 0 or k == len(recs):
                print(f"[eval {dataset}{suffix}] {k}/{len(recs)} 枚", flush=True)

    write_rater_csv(rater_rows, RESULTS_DIR / f"rater_vcdr_{dataset}{suffix}.csv")
    if dataset == "chaksu" and not use_staple and not raw_pred:
        write_bosch5_rater_table(paths)
        write_near_copy_rater_table(paths)

    # 2. 予測の評価結果（行の並びは従来どおりモデル順 → 画像順）
    pred_rows: list[dict] = []
    for model, _, _ in models_here:
        pred_rows += pred_by_model[model]
        n_fail = sum(r["model_failed"] for r in pred_by_model[model])
        print(f"[eval] {model}: 失敗（disc 空）{n_fail} 件")

    if pred_rows:
        pred_csv = RESULTS_DIR / f"per_image_metrics_{dataset}{suffix}.csv"
        with open(pred_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            w.writeheader()
            w.writerows(pred_rows)
        print(f"Wrote {pred_csv} ({len(pred_rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["chaksu", "refuge_test", "papila"])
    ap.add_argument("--staple", action="store_true", help="感度分析：STAPLE 融合で評価")
    ap.add_argument("--raw-pred", action="store_true", help="感度分析：予測を整形しないで評価")
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()
    evaluate_dataset(args.dataset, use_staple=args.staple, allow_unfrozen=args.allow_unfrozen, raw_pred=args.raw_pred)


if __name__ == "__main__":
    main()
