"""
plan4 共通設定・パス定義・解析計画の固定チェック（SHA-256）。
大容量データ・中間ファイル・チェックポイントは環境変数 PLAN4_DATA 配下に置く。
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# リポジトリ側パス（plan4/ 直下）
REPO_DIR = Path(__file__).resolve().parent.parent
PLAN_PATH = REPO_DIR / "analysis_plan.md"
RESULTS_DIR = REPO_DIR / "results"
FIGURES_DIR = REPO_DIR / "figures"

# 計画書固定後に SHA-256（16進小文字64桁）をここへ記録する。未固定時は None。
# ハッシュは「逸脱の記録」見出しより上の本文だけを対象とする（plan_sha256 参照）。
PLAN_FROZEN_SHA256: str | None = "7a16b0932b48d73450c825cca2ec12639b4b65848263e5f7934c282c19cf0b58"  # 2026-12-04 固定
PLAN_DEVIATION_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(?:\d+\.[ \t]*)?逸脱の記録[ \t]*\r?$", re.MULTILINE)

# 実験定数（analysis_plan.md と一致させる）
SEED = 20261129
# U-Net は H3a のため3シードで学習する（先頭が主解析・MedSAM2 自動枠に使うシード）
UNET_SEEDS = (20261129, 20261130, 20261131)
IMG_SIZE = 512
UNET_EPOCHS = 40
RETFOUND_EPOCHS = 40
NNUNET_DATASET_ID = 401
NNUNET_DATASET_NAME = f"Dataset{NNUNET_DATASET_ID}_RefugeDiscCup"
NNUNET_FOLDS = (0, 1, 2, 3, 4)

# 統計定数
# Holm の最小閾値 0.05/17 ≈ 0.0029 の付近で p 値の刻み（2/(B+1)）を十分細かくするため 10,000 回
N_BOOT = 10000
ALPHA = 0.05
H3A_DICE_PLATEAU_TOL = 0.02
# H3a：頭打ち集合がこの数未満のシードは判定不能（候補が少ないと Δrel が小さく出て「代替指標になる」に偏るため）
H3A_MIN_PLATEAU_EPOCHS = 5
# モデル失敗率がこの値を超えたら、結果が補完に依存することを明記する（§4.5）
FAILURE_RATE_FLAG = 0.05
# H3c Remidio の患者内相関の感度分析：理論上の拡大係数（全例が両眼ペアで完全相関と仮定）
H3C_CLUSTER_INFLATION_THEORETICAL = 2.0 ** 0.5
# H3a：Δrel の CI 上限 < 0.15 で「代替指標になる」、分散確認を通り CI 下限 > 0.15 で「ならない」。τ は記述のみ
H3A_LOA_REL_DIFF_THRESHOLD = 0.15
H3C_NONINF_MARGIN = 0.03
# H3c の確認的判定は Remidio のみ（Forus・Bosch は小標本のため推定値の報告のみ）
H3C_CONFIRMATORY_DEVICE = "Remidio"
H3D_VCDR_THRESHOLDS = (0.6, 0.7)
H3D_DISC_TAIL_PCT = 5.0
H3D_DISAGREE_TOP_PCT = 10.0
H3E_BIAS_THRESHOLD = -0.04

# 確認的検定の族（Holm 補正の対象）に入れるモデル
H3B_MODELS = ("unet_best", "nnunet", "retfound_frozen", "retfound_lora")
H3C_MODELS = ("nnunet", "retfound_frozen", "retfound_lora")
H3D_MODELS = ("nnunet", "retfound_frozen", "retfound_lora")
H3E_MODELS = ("medsam2_auto", "medsam2_oracle")
# H3e の確認的判定は自動枠のみ（オラクル枠は陥凹の縦の範囲をほぼ与えるため、性能の上限として記述のみ）
H3E_CONFIRMATORY_MODEL = "medsam2_auto"
# 感度分析だけに使うモデル。確認的検定の族には入れず、主解析の表とは別のファイルに出す。
# retfound_lora_orig は計画どおりに学習した M3b（LoRA・デコーダとも lr=1e-4）。計画書 §9、2026-12-04
SENSITIVITY_MODELS = ("retfound_lora_orig",)
# 抜いた評価者ごとに予測が異なるモデル（オラクル枠を C_{-g} から作る）
PER_GRADER_MODELS = ("medsam2_oracle",)

# MedSAM2：公式リポジトリ bowang-lab/MedSAM2 の medsam2_infer_3D_CT.py が
# MedSAM2_latest.pt と組で既定にしている設定（image_size: 512）。2026-11-30 確認。
MEDSAM2_CONFIG = "configs/sam2.1_hiera_t512.yaml"
MEDSAM2_IMG_SIZE = 512

# Chákṣu 機種・評価者仕様。2026-12-03 に配布物の二値マスク（3.0）を各評価者の手描き輪郭（2.0）と照合した：
# - Forus：Expert 1 欄の中身は Expert 5 の輪郭（Expert 1 本人の二値マスクは配布されていない）
# - Bosch：Expert 3 欄には元になる手描き輪郭がなく、出どころを確かめられない
# 主解析ではこれらの欄を使わない。Bosch の Expert 3 を加えた5人版は感度分析（H3c の Bosch と拡大係数）に使う。
CHAKSU_DEVICES = ("Remidio", "Forus", "Bosch")
CHAKSU_EXPERTS = ("Expert1", "Expert2", "Expert3", "Expert4", "Expert5")
CHAKSU_EXCLUDED_RATERS: dict[str, tuple[str, ...]] = {"Forus": ("Expert1",), "Bosch": ("Expert3",)}
CHAKSU_EXCLUDED_RATERS_BOSCH5: dict[str, tuple[str, ...]] = {"Forus": ("Expert1",)}
CHAKSU_EXPECTED_COUNTS = {"Remidio": 1074, "Forus": 126, "Bosch": 145}  # 配布物の枚数（除外前）

# 評価者マスクの品質基準（計画書 §2.2）。整形（clean_mask）後の disc・cup で判定し、該当する画像は画像ごと除く。
# 閾値は評価者マスクの分布を点検して決めた（モデルの出力と指標は未計算の時点）。該当例と正常例の間に大きな切れ目がある。
MASK_QC_CUP_DISC_MAX = 0.9          # cup 面積 ≥ 0.9 × 同じ評価者の disc 面積なら欄の取り違えとみなす
# disc 面積 ÷ 同じ画像の他の評価者の disc 面積の中央値がこれ未満なら不備（閉じていない輪郭、欄の取り違え）。
# 上限は設けない。REFUGE Test-400 に 2.16 倍（縦径は 1.3 倍）の正常な大きめの描画があり、評価者間のばらつきと区別できないため。
MASK_QC_DISC_MIN_RATIO = 0.5
# 評価者どうしの写し（計画書 §2.2）。同じ画像の評価者の組で、整形後の disc の Dice がこれ以上、
# または cup の Dice がこれ以上なら、2人の注釈がほぼ同一とみなし、画像ごと除く。
# 閾値は評価者どうしの Dice の分布を点検して決めた（モデルの出力と指標は未計算の時点）。
# 写しの区間の外での最大は disc 0.991、cup 0.982 だった。
NEAR_COPY_DISC_DICE = 0.995
NEAR_COPY_CUP_DICE = 0.99
# 上の基準に該当した画像（2026-12-03 に確定）。p4_verify_data.py が基準を計算し直し、この一覧と一致しなければ停止する。
CHAKSU_EXCLUDED_IMAGES: dict[str, str] = {
    "Train_Remidio_IMG_3480": "Expert2: disc 欄が cup 欄と画素単位で同一",
    "Train_Remidio_IMG_2540": "Expert3: disc 欄に cup 大のマスク",
    "Train_Remidio_IMG_2542": "Expert3: disc 欄に cup 大のマスク",
    "Train_Remidio_IMG_2543": "Expert3: disc 欄に cup 大のマスク",
    "Train_Remidio_IMG_2544": "Expert3: disc 欄に cup 大のマスク",
    "Train_Remidio_IMG_2545": "Expert3: disc 欄に cup 大のマスク",
    "Train_Remidio_IMG_2546": "Expert3: disc 欄に cup 大のマスク",
    "Test_Remidio_IMG_3977": "Expert5: cup 欄に disc 大のマスク",
    "Train_Bosch_Image145": "Expert2: disc が閉じていない輪郭線だけ",
}
# Bosch 5人版の感度分析で追加して除く画像（主解析で使わない Expert3 欄の不備）
CHAKSU_EXCLUDED_IMAGES_BOSCH5: dict[str, str] = {
    "Train_Bosch_Image162": "Expert3: disc が閉じていない輪郭線だけ",
    "Test_Bosch_P28_Image1": "Expert3: disc が閉じていない輪郭線だけ",
}
# 全画素が一致する重複画像（2026-12-03 に確定。すべて Bosch）：{除く画像: 残す画像}。各組の後の番号を除く。
# 評価者は2枚を別々に注釈している。p4_verify_data.py が重複を探し直し、この一覧と一致しなければ停止する。
CHAKSU_DUPLICATE_IMAGES: dict[str, str] = {
    "Train_Bosch_Image120": "Train_Bosch_Image102",
    "Train_Bosch_Image128": "Train_Bosch_Image107",
    "Train_Bosch_Image144": "Train_Bosch_Image108",
    "Train_Bosch_Image145": "Train_Bosch_Image109",
    "Train_Bosch_Image157": "Train_Bosch_Image156",
    "Train_Bosch_Image169": "Train_Bosch_Image168",
    "Test_Bosch_P29_Image2": "Test_Bosch_P16_Image1",
}
# 評価者どうしの写しの基準（NEAR_COPY_*）に該当した画像（2026-12-04 に確定）。品質基準と重複で除いた画像は数えない。
# すべて Remidio の Train で、Expert4 と Expert5（232 枚）、Expert2 と Expert3（36 枚）、Expert3 と Expert4（1 枚）。
# p4_verify_data.py が基準を計算し直し、この一覧と一致しなければ停止する。下は Train_Remidio_IMG_ の番号。
_NEAR_COPY_REMIDIO_NUMS = """
    2431 2432 2433 2434 2438 2439 2440 2443 2444 2445 2446 2447
    2448 2449 2450 2451 2452 2453 2454 2456 2457 2458 2459 2460
    2463 2464 2465 2466 2467 2468 2469 2470 2471 2472 2475 2476
    2477 2478 2479 2480 2481 2482 2483 2484 2485 2486 2487 2488
    2489 2490 2491 2492 2493 2494 2495 2496 2497 2498 2499 2500
    2501 2502 2503 2504 2505 2506 2507 2508 2509 2510 2511 2512
    2516 2519 2520 2521 2522 2523 2524 2525 2526 2527 2528 2529
    2530 2531 2532 2533 2534 2535 2536 2537 2538 2539 2541 2547
    2548 2549 2550 2551 2552 2553 2554 2555 2556 2557 2558 2559
    2560 2561 2562 2563 2564 2565 2566 2567 2568 2569 2570 2571
    2572 2573 2574 2575 2576 2577 2578 2579 2580 2581 2582 2583
    2584 2585 2586 2637 2639 2640 2641 2642 2643 2645 2646 2647
    2648 2649 2650 2652 2657 2658 2660 2662 2663 2665 2666 2667
    2668 2670 2671 2672 2673 2674 2677 2678 2679 2680 2681 2682
    2683 2685 2686 2712 3213 3214 3215 3216 3217 3218 3219 3220
    3221 3222 3223 3225 3226 3227 3228 3229 3230 3231 3232 3233
    3234 3235 3236 3237 3238 3239 3240 3241 3242 3243 3244 3245
    3246 3247 3248 3249 3250 3251 3252 3253 3254 3255 3256 3257
    3258 3261 3262 3263 3264 3265 3266 3267 3268 3270 3271 3272
    3274 3275 3276 3277 3278 3282 3283 3285 3286 3287 3288 3292
    3293 3294 3295 3296 3297 3298 3299 3302 3303 3304 3305 3306
    3307 3308 3309 3310 3312 3313 3314 3315 3316 3317 3318 3319
    3320 3321 3322 3323 3324
"""
CHAKSU_NEAR_COPY_IMAGES: frozenset[str] = frozenset(
    f"Train_Remidio_IMG_{n}" for n in _NEAR_COPY_REMIDIO_NUMS.split()
)
# Bosch 5人版で追加して除く画像（主解析で使わない Expert3 欄と Expert4 の乳頭がほぼ同一）
CHAKSU_NEAR_COPY_IMAGES_BOSCH5: frozenset[str] = frozenset({"Train_Bosch_Image172"})
# REFUGE Test-400 で写しの基準に当たった画像。陥凹の Dice は 0.94 と 0.82 で、写しとは限らないが、同じ基準で除く。
REFUGE_TEST_NEAR_COPY_IMAGES: frozenset[str] = frozenset({"0485", "0661"})
REFUGE_TEST_ANALYSIS_COUNT = 398
# 主解析で除く画像の全体（品質基準 ∪ 重複 ∪ 写し）と、除いた後の枚数
CHAKSU_DROPPED_IMAGES: frozenset[str] = (
    frozenset(CHAKSU_EXCLUDED_IMAGES) | frozenset(CHAKSU_DUPLICATE_IMAGES) | CHAKSU_NEAR_COPY_IMAGES
)
CHAKSU_ANALYSIS_COUNTS = {"Remidio": 797, "Forus": 126, "Bosch": 138}
CHAKSU_EXPECTED_RATERS = {"Remidio": 5, "Forus": 4, "Bosch": 4}
REFUGE_TEST_RATERS = 7
PAPILA_RATERS = 2


def expected_n_raters(dataset: str, device: str) -> int:
    """データセット・機種ごとに期待される評価者数を返す。"""
    ds = dataset.lower()
    if ds == "chaksu":
        return CHAKSU_EXPECTED_RATERS[device]
    if ds == "refuge":
        return REFUGE_TEST_RATERS
    if ds == "papila":
        return PAPILA_RATERS
    raise ValueError(f"未知のデータセット: {dataset}")


def get_data_root() -> Path:
    """環境変数 PLAN4_DATA を返す。未設定なら停止する。"""
    val = os.environ.get("PLAN4_DATA")
    if not val:
        raise RuntimeError(
            "環境変数 PLAN4_DATA が未設定です（例: E:\\research_data\\plan4）。"
        )
    return Path(val)


def data_paths(root: Path | None = None) -> dict[str, Path]:
    """PLAN4_DATA 配下の標準パス辞書を返す。"""
    r = root if root is not None else get_data_root()
    return {
        "root": r,
        "raw_refuge": r / "raw" / "refuge",
        "raw_chaksu": r / "raw" / "chaksu",
        "raw_papila": r / "raw" / "papila",
        "weights": r / "weights",
        "retfound_ckpt": r / "weights" / "RETFound_mae_natureCFP.pth",
        "medsam2_ckpt": r / "weights" / "MedSAM2_latest.pt",
        "processed": r / "processed",
        "nnunet_raw": r / "nnunet" / "raw",
        "nnunet_preprocessed": r / "nnunet" / "preprocessed",
        "nnunet_results": r / "nnunet" / "results",
        "checkpoints": r / "checkpoints",
        "preds": r / "preds",
    }


def plan_hashed_bytes(path: Path = PLAN_PATH) -> bytes:
    """
    ハッシュ対象とする計画書本文（「逸脱の記録」見出しの直前まで）のバイト列を返す。
    固定後に逸脱の記録へ追記してもハッシュが変わらないようにするため。
    """
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    m = PLAN_DEVIATION_HEADING_RE.search(text)
    if m is None:
        raise RuntimeError(f"{path.name} に「逸脱の記録」見出しが見つかりません。")
    return text[: m.start()].encode("utf-8")


def plan_sha256(path: Path = PLAN_PATH) -> str:
    """analysis_plan.md の「逸脱の記録」より上の本文の SHA-256 を計算する。"""
    return hashlib.sha256(plan_hashed_bytes(path)).hexdigest()


def require_frozen_plan(allow_unfrozen: bool = False) -> str:
    """
    検証データに対する推論・統計実行前に解析計画が固定済みかを検証する。
    allow_unfrozen=True は単体テスト・デバッグ専用。
    """
    actual = plan_sha256()
    if allow_unfrozen:
        return actual
    if PLAN_FROZEN_SHA256 is None:
        raise RuntimeError(
            "analysis_plan.md が未固定です。Chákṣu インベントリ確認後に "
            f"SHA-256 ({actual}) を p4_config.PLAN_FROZEN_SHA256 に記録してください。"
        )
    if actual != PLAN_FROZEN_SHA256:
        raise RuntimeError(
            f"analysis_plan.md の SHA-256 が固定値と一致しません。\n"
            f"  期待: {PLAN_FROZEN_SHA256}\n  実際: {actual}"
        )
    return actual
