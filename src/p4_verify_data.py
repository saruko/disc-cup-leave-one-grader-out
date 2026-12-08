"""
データ展開とインベントリ検証（実行手順 1）。
REFUGE / Chákṣu / PAPILA の枚数・評価者数・マスク有効性を確認し、
results/data_inventory.csv を出力する。モデルの評価は一切行わない。
仕様（枚数・評価者数・image_id の一意性・全データセットのマスク極性）を満たさなければ停止する。
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

from p4_config import (
    CHAKSU_ANALYSIS_COUNTS,
    CHAKSU_DROPPED_IMAGES,
    CHAKSU_DUPLICATE_IMAGES,
    CHAKSU_EXCLUDED_IMAGES,
    CHAKSU_EXCLUDED_IMAGES_BOSCH5,
    CHAKSU_EXCLUDED_RATERS,
    CHAKSU_EXCLUDED_RATERS_BOSCH5,
    CHAKSU_EXPECTED_COUNTS,
    CHAKSU_NEAR_COPY_IMAGES,
    CHAKSU_NEAR_COPY_IMAGES_BOSCH5,
    REFUGE_TEST_ANALYSIS_COUNT,
    REFUGE_TEST_NEAR_COPY_IMAGES,
    REFUGE_TEST_RATERS,
    RESULTS_DIR,
    data_paths,
)
from p4_data import (
    PAPILA_ZIP,
    SampleRecord,
    check_mask_polarity,
    check_rater_counts,
    extract_chaksu,
    extract_papila,
    extract_refuge,
    find_duplicate_images,
    mask_qc_flags,
    near_copy_flags,
    scan_chaksu,
    scan_papila,
    scan_refuge,
)


def check_unique_ids(recs: list[SampleRecord], name: str) -> None:
    dup = sorted(i for i, n in Counter(r.image_id for r in recs).items() if n > 1)
    if dup:
        raise RuntimeError(f"{name}: image_id が重複しています: {dup[:10]}")


def check_chaksu_inventory(recs: list[SampleRecord], expected: dict[str, int] = CHAKSU_ANALYSIS_COUNTS) -> None:
    """
    Chákṣu の機種別枚数（既定は主解析の Remidio 797・Forus 126・Bosch 138）、評価者数、ID の一意性を確認する。
    使わない評価者（CHAKSU_EXCLUDED_RATERS：Forus の Expert1、Bosch の Expert3）と、
    品質基準・重複・写しで除いた画像（CHAKSU_DROPPED_IMAGES）が混ざっていないことも確かめる。
    """
    check_unique_ids(recs, "Chákṣu")
    counts = Counter(r.device for r in recs)
    if dict(counts) != expected:
        raise RuntimeError(f"Chákṣu 機種別枚数が仕様と異なります: {dict(counts)}（期待 {expected}）")
    check_rater_counts(recs)
    bad = [(r.image_id, e) for r in recs for e in CHAKSU_EXCLUDED_RATERS.get(r.device, ()) if e in r.rater_masks]
    if bad:
        raise RuntimeError(f"使わない評価者のマスクが含まれています（image_id, 評価者）: {bad[:5]}")
    leaked = sorted(r.image_id for r in recs if r.image_id in CHAKSU_DROPPED_IMAGES)
    if leaked:
        raise RuntimeError(f"除いた画像が含まれています: {leaked}")


def check_duplicates(found: dict[str, str], expected: dict[str, str], name: str) -> None:
    """全画素が一致する重複画像が、事前に確定した一覧と一致することを確かめる（計画書 §2.2）。"""
    if found != expected:
        raise RuntimeError(f"{name}: 重複画像が一覧と一致しません。見つかった {found}、一覧 {expected}")


def check_mask_qc(flags: list[dict], expected_ids: set[str], name: str) -> None:
    """品質基準に該当した画像が、事前に確定した除外一覧と一致することを確かめる（計画書 §2.2）。"""
    got = {f["image_id"] for f in flags}
    if got != expected_ids:
        raise RuntimeError(
            f"{name}: 品質基準に該当する画像が除外一覧と一致しません。"
            f" 一覧にない該当 {sorted(got - expected_ids)}、該当しない一覧 {sorted(expected_ids - got)}"
        )


def check_near_copy(flags: list[dict], expected_ids: set[str] | frozenset[str], name: str) -> None:
    """写しの基準に該当した画像が、事前に確定した一覧と一致することを確かめる（計画書 §2.2）。"""
    got = {f["image_id"] for f in flags}
    if got != set(expected_ids):
        raise RuntimeError(
            f"{name}: 写しの基準に該当する画像が一覧と一致しません。"
            f" 一覧にない該当 {sorted(got - set(expected_ids))}、該当しない一覧 {sorted(set(expected_ids) - got)}"
        )


def refuge_polarity_rows(ref_dir) -> list[dict]:
    """REFUGE のマスク種類ごとに画素値の種類を集計し、cup < disc と vCDR 中央値を検証する。"""
    rows = []
    for split in ("Training-400", "Validation-400"):
        recs = scan_refuge(ref_dir, split)
        res = check_mask_polarity(
            [(r.image_id, r.consensus_disc_path, r.consensus_cup_path) for r in recs], invert=True
        )
        rows.append({"mask_type": f"{split} fused bmp", **res})
    recs = scan_refuge(ref_dir, "Test-400")
    for k in range(1, REFUGE_TEST_RATERS + 1):
        pairs = [(r.image_id, *r.rater_masks[f"Rater{k}"]) for r in recs if f"Rater{k}" in r.rater_masks]
        res = check_mask_polarity(pairs, invert=False)
        rows.append({"mask_type": f"Test-400 seg png Rater{k}", **res})
    return rows


def rater_polarity_rows(recs: list[SampleRecord], label: str) -> list[dict]:
    """評価者別マスク（Chákṣu・PAPILA）の画素値の種類を評価者ごとに集計し、cup < disc と vCDR 中央値を検証する。"""
    rows = []
    raters = sorted({g for r in recs for g in r.rater_masks})
    for g in raters:
        pairs = [(r.image_id, *r.rater_masks[g]) for r in recs if g in r.rater_masks]
        res = check_mask_polarity(pairs, invert=False)
        rows.append({"mask_type": f"{label} {g}", **res})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-missing", action="store_true", help="未配置データセットを飛ばして確認する")
    args = ap.parse_args()

    paths = data_paths()
    proc = paths["processed"]
    rows: list[dict] = []
    qc_rows: list[dict] = []
    clean_rows: list[dict] = []  # 整形で変わった評価者マスク（計画書 §4.1）
    # マスク極性の確認は REFUGE・Chákṣu・PAPILA のすべてで行う（評価者マスクの値域・反転を見落とさないため）
    polarity: list[dict] = []

    # 1. REFUGE
    refuge_zip = paths["raw_refuge"] / "REFUGE.zip"
    if refuge_zip.exists():
        ref_dir = extract_refuge(refuge_zip, proc / "refuge")
        for split in ("Training-400", "Validation-400", "Test-400"):
            recs = scan_refuge(ref_dir, split, excluded_images=set())
            if len(recs) != 400:
                raise RuntimeError(f"REFUGE {split} 枚数異常: {len(recs)}")
            check_unique_ids(recs, f"REFUGE {split}")
            if split == "Test-400":
                check_rater_counts(recs)
                flags = mask_qc_flags(recs, clean_rows)
                check_mask_qc(flags, set(), "REFUGE Test-400")
                check_duplicates(find_duplicate_images(recs), {}, "REFUGE Test-400")
                nc = near_copy_flags(recs)
                check_near_copy(nc, REFUGE_TEST_NEAR_COPY_IMAGES, "REFUGE Test-400")
                qc_rows += [{**f, "analysis": "near_copy"} for f in nc]
                recs = scan_refuge(ref_dir, split)
                if len(recs) != REFUGE_TEST_ANALYSIS_COUNT:
                    raise RuntimeError(f"REFUGE Test-400 の主解析の枚数異常: {len(recs)}")
            rater_counts = Counter(len(r.rater_masks) for r in recs)
            rows.append(
                {
                    "dataset": "REFUGE",
                    "split_or_device": split,
                    "n_images": len(recs),
                    "n_patients": "",
                    "rater_count_dist": dict(sorted(rater_counts.items())),
                }
            )
        polarity += refuge_polarity_rows(ref_dir)
    elif not args.skip_missing:
        raise FileNotFoundError(f"REFUGE.zip がありません: {refuge_zip}")

    # 2. Chákṣu
    if (paths["raw_chaksu"] / "Train.zip").exists() and (paths["raw_chaksu"] / "Test.zip").exists():
        ch_dir = extract_chaksu(paths["raw_chaksu"], proc / "chaksu")
        # 品質基準：除外前の全画像で計算し直し、確定した除外一覧と一致することを確かめる
        raw = scan_chaksu(ch_dir, excluded_images={})
        raw_counts = dict(Counter(r.device for r in raw))
        if raw_counts != CHAKSU_EXPECTED_COUNTS:
            raise RuntimeError(f"Chákṣu 機種別枚数（除外前）が仕様と異なります: {raw_counts}")
        flags = mask_qc_flags(raw, clean_rows)
        check_mask_qc(flags, set(CHAKSU_EXCLUDED_IMAGES), "Chákṣu 主解析")
        qc_rows += [{**f, "analysis": "primary"} for f in flags]
        dups = find_duplicate_images(raw)
        check_duplicates(dups, CHAKSU_DUPLICATE_IMAGES, "Chákṣu")
        dev_of = {r.image_id: r.device for r in raw}
        qc_rows += [{"analysis": "duplicate", "dataset": "Chaksu", "device": dev_of[d], "image_id": d,
                     "reason": f"duplicate_of:{k}"} for d, k in sorted(dups.items())]
        # 写し：品質基準と重複で除いた画像を除いて計算する
        pre = set(CHAKSU_EXCLUDED_IMAGES) | set(CHAKSU_DUPLICATE_IMAGES)
        nc = near_copy_flags([r for r in raw if r.image_id not in pre])
        check_near_copy(nc, CHAKSU_NEAR_COPY_IMAGES, "Chákṣu 主解析")
        qc_rows += [{**f, "analysis": "near_copy"} for f in nc]
        raw5 = [r for r in scan_chaksu(ch_dir, excluded=CHAKSU_EXCLUDED_RATERS_BOSCH5, excluded_images={})
                if r.device == "Bosch"]
        flags5 = mask_qc_flags(raw5)
        exp5 = {i for i in CHAKSU_EXCLUDED_IMAGES if "_Bosch_" in i} | set(CHAKSU_EXCLUDED_IMAGES_BOSCH5)
        check_mask_qc(flags5, exp5, "Chákṣu Bosch 5人版")
        qc_rows += [{**f, "analysis": "bosch5_sensitivity"} for f in flags5]
        nc5 = near_copy_flags([r for r in raw5 if r.image_id not in pre | exp5])
        check_near_copy(nc5, CHAKSU_NEAR_COPY_IMAGES_BOSCH5, "Chákṣu Bosch 5人版")
        qc_rows += [{**f, "analysis": "near_copy_bosch5"} for f in nc5]
        recs = scan_chaksu(ch_dir)
        check_chaksu_inventory(recs)
        polarity += rater_polarity_rows(recs, "Chaksu")
        by_dev: dict[str, list] = {}
        for r in recs:
            by_dev.setdefault(r.device, []).append(r)
        for dev, sub in sorted(by_dev.items()):
            rater_counts = Counter(len(r.rater_masks) for r in sub)
            pids = {r.patient_id for r in sub if r.patient_id}
            rows.append(
                {
                    "dataset": "Chaksu",
                    "split_or_device": dev,
                    "n_images": len(sub),
                    "n_patients": len(pids) if pids else "",
                    "rater_count_dist": dict(sorted(rater_counts.items())),
                }
            )
    elif not args.skip_missing:
        raise FileNotFoundError(
            f"Chákṣu の Train.zip / Test.zip が未配置です: {paths['raw_chaksu']}"
        )

    # 3. PAPILA
    if (paths["raw_papila"] / PAPILA_ZIP).exists():
        pap_dir = extract_papila(paths["raw_papila"] / PAPILA_ZIP, proc / "papila")
        recs = scan_papila(pap_dir)
        check_unique_ids(recs, "PAPILA")
        check_rater_counts(recs)
        check_mask_qc(mask_qc_flags(recs, clean_rows), set(), "PAPILA")
        check_duplicates(find_duplicate_images(recs), {}, "PAPILA")
        check_near_copy(near_copy_flags(recs), set(), "PAPILA")
        polarity += rater_polarity_rows(recs, "PAPILA")
        rater_counts = Counter(len(r.rater_masks) for r in recs)
        pids = {r.patient_id for r in recs if r.patient_id}
        if len(recs) != 488 or len(pids) != 244:
            raise RuntimeError(f"PAPILA 枚数・患者数異常: images={len(recs)}, patients={len(pids)}")
        rows.append(
            {
                "dataset": "PAPILA",
                "split_or_device": "Topcon_TRC_NW400",
                "n_images": len(recs),
                "n_patients": len(pids),
                "rater_count_dist": dict(sorted(rater_counts.items())),
            }
        )
    elif not args.skip_missing:
        raise FileNotFoundError(f"PAPILA の原本がありません（figshare の PAPILA.zip）: {paths['raw_papila'] / PAPILA_ZIP}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if polarity:
        with open(RESULTS_DIR / "mask_pixel_values.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(polarity[0].keys()))
            w.writeheader()
            w.writerows(polarity)
        for r in polarity:
            print("  [polarity]", r)

    # 品質基準に該当した評価者マスク（除いた画像の一覧と理由）
    with open(RESULTS_DIR / "excluded_images.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["analysis", "dataset", "device", "image_id", "rater", "reason",
                "disc_area", "cup_area", "cup_disc_ratio", "disc_vs_others", "dice_disc", "dice_cup"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in cols} for r in qc_rows)

    if clean_rows:
        # 主解析で使う評価者マスクのうち、整形で変わった枚数（除いた画像は数えない）
        cr = [r for r in clean_rows
              if r["image_id"] not in (CHAKSU_DROPPED_IMAGES if r["dataset"] == "Chaksu" else REFUGE_TEST_NEAR_COPY_IMAGES)]
        agg: dict[tuple, list[int]] = {}
        for r in cr:
            a = agg.setdefault((r["dataset"], r["device"], r["rater"]), [0, 0, 0])
            a[0] += 1
            a[1] += int(r["disc_changed"])
            a[2] += int(r["cup_changed"])
        with open(RESULTS_DIR / "mask_cleaning_counts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "device", "rater", "n_masks", "n_disc_changed", "n_cup_changed"])
            for k, v in sorted(agg.items()):
                w.writerow([*k, *v])

    out_csv = RESULTS_DIR / "data_inventory.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dataset", "split_or_device", "n_images", "n_patients", "rater_count_dist"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")
    for r in rows:
        print(" ", r)


if __name__ == "__main__":
    main()
