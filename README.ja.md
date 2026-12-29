# 視神経乳頭・乳頭陥凹セグメンテーションの、評価者を1人ずつ除く評価

[English README](README.md)

このリポジトリには、次の2つの問いを調べた研究のコード、固定した解析計画、結果を置いている。

1. Dice 係数は、垂直 C/D 比（vCDR）の一致の代替指標になるか。
2. セグメンテーションモデルを評価者とどう比べるべきか。

2つ目の問いに対して、本研究は**評価者を1人ずつ除く比較（leave-one-grader-out、LOGO）**を用いる。評価者を1人ずつ順に除き、除いた評価者とモデルを、残りの評価者の同じ合議と比べる。一致は vCDR の 95% 一致限界（LoA）で測る。

この研究の論文は準備中である。出版されたら、ここに引用情報を加える。

## 中身

| 場所 | 内容 |
| --- | --- |
| `analysis_plan.md` | 解析計画書。評価用データでモデルを評価する前の 2026-12-04 に固定した |
| `src/` | データの確認、学習、推論、評価、統計、作図 |
| `tests/` | 合成データによる単体テスト（`pytest`） |
| `results/` | 結果の表（CSV）。画像ごとの指標と評価者ごとの vCDR を含む |

画像、マスク、モデルの重み、チェックポイント、予測マスクは含まない。データと重みは、それぞれの公開元から入手する（後述）。

## 固定した解析計画

仮説（H3a〜H3e）、マージン、判定基準、感度分析は、2026-12-04 に `analysis_plan.md` で固定した。見出し「逸脱の記録」より上の本文の SHA-256 は次のとおりである。

```
7a16b0932b48d73450c825cca2ec12639b4b65848263e5f7934c282c19cf0b58
```

固定後に「逸脱の記録」へ追記しても、ハッシュは変わらない。ハッシュの対象はファイルの一部なので、`sha256sum` などでファイル全体から求めた値とは一致しない。次のコマンドで確かめる。

```bash
cd src
python -c "from p4_config import plan_sha256; print(plan_sha256())"
```

この値が `src/p4_config.py` の `PLAN_FROZEN_SHA256` と一致しないと、推論と統計は実行されない。ハッシュは改行コードに左右されるため、計画書は Windows の改行（CRLF）のまま保存し、`.gitattributes` でチェックアウト時にも変わらないようにした。

モデルの学習での計画からの逸脱は1件である。評価を行う前に、RETFound-LoRA の復号器の学習率を 3×10⁻⁴ に引き上げた。計画どおりのモデル（`retfound_lora_orig`）は感度分析として評価した。逸脱は、主な結果を見た後に加えた事後解析とあわせて、`analysis_plan.md` の末尾に記録している。

## 環境

- Python 3.12。Windows 11、NVIDIA RTX 5080 1枚、PyTorch 2.11.0+cu128 で動作を確かめた。
- `requirements.txt` のパッケージを入れる。
- MedSAM2 の推論には、[MedSAM2](https://github.com/bowang-lab/MedSAM2)（コミット `332f30d420f1d1b08e2a79b3ae6a602458808383`）に同梱の `sam2` を使う。重み `MedSAM2_latest.pt` と設定 `configs/sam2.1_hiera_t512.yaml` は、facebookresearch/sam2 には含まれない。

```bash
git clone https://github.com/bowang-lab/MedSAM2.git
pip install "hydra-core>=1.3.2" "iopath>=0.1.10"
SAM2_BUILD_CUDA=0 pip install --no-build-isolation --no-deps -e MedSAM2
```

## データと重み

大きなファイルはリポジトリの外、環境変数 `PLAN4_DATA` が示すフォルダに置く。設定がないとスクリプトは停止する。

| 項目 | 入手先 | `$PLAN4_DATA` の下の置き場所 |
| --- | --- | --- |
| REFUGE（1,200 枚、評価者7人） | Hugging Face `jiayuanz3/REFUGE` | `raw/refuge/REFUGE.zip` |
| Chákṣu（1,345 枚、評価者5人） | figshare、doi:10.6084/m9.figshare.20123135 | `raw/chaksu/Train.zip`、`raw/chaksu/Test.zip` |
| PAPILA v1.1（488 枚、評価者2人） | figshare、doi:10.6084/m9.figshare.14798004 | `raw/papila/PAPILA.zip` |
| RETFound の重み | Hugging Face `YukunZhou/RETFound_mae_natureCFP` | `weights/RETFound_mae_natureCFP.pth` |
| MedSAM2 の重み | Hugging Face `wanglab/MedSAM2` | `weights/MedSAM2_latest.pt` |

各データの利用条件に従い、原著論文を引用すること。

## 解析の再現

`PLAN4_DATA` を設定し、`src/` からスクリプトを実行する（PowerShell では `$env:PLAN4_DATA = "D:\data\plan4"`）。

```bash
export PLAN4_DATA=/path/to/plan4_data
cd src
```

1. **データの確認**
   - `python p4_verify_data.py`：データを展開し、`results/data_inventory.csv`、`results/excluded_images.csv`、`results/mask_cleaning_counts.csv` を出力する。評価者マスクの品質基準を計算し直し、除外した画像が `p4_config.py` の一覧と違えば停止する。
   - `python p4_chaksu_qc.py`：Chákṣu の評価者マスクを手描きの輪郭と照合し、`results/chaksu_mask_qc*.csv` を出力する。
   - `python -m pytest ../tests`：単体テストを実行する。
2. **学習**（REFUGE の学習用と検証用のデータだけを使う）
   - U-Net：3つのシードで 40 エポック学習し、全エポックを保存する。`python p4_train.py --model unet --seed 20261129` を実行し、`--seed 20261130` と `--seed 20261131` でも同じように実行する。
   - RETFound-Frozen：`python p4_train.py --model retfound_frozen`
   - RETFound-LoRA：`python p4_train.py --model retfound_lora`。感度分析用の計画どおりのモデルは `--model retfound_lora_orig`。
   - nnU-Net 2D（5 分割）：`python p4_nnunet.py prepare` のあと `python p4_nnunet.py train`
3. **推論**：`ds` を `chaksu`、`refuge_test`、`papila` のそれぞれにして実行する。
   - `python p4_predict.py --model unet_all --dataset ds`：H3a のために、U-Net の全チェックポイントを評価する。
   - `--model` を `unet_best`、`retfound_frozen`、`retfound_lora`、`retfound_lora_orig`、`medsam2_auto`、`medsam2_oracle` にして繰り返す。
   - `python p4_nnunet.py predict --dataset ds`
4. **評価・統計・作図**：`ds` ごとに実行する。
   - `python p4_eval.py --dataset ds`：Chákṣu の統計は患者内相関の解析に PAPILA を使うため、`papila` を `chaksu` より先に実行する。
   - `python p4_stats.py --dataset ds`：主解析と complete-case 解析（`*_cc.csv`）を出力する。ブートストラップは 10,000 回で、確認的検定は Holm 補正後の p で判定する。
   - 必要なら `python p4_plot.py --dataset ds` で確認用の図を `figures/` に描く。
   - 感度分析では、`p4_eval.py` と `p4_stats.py` の両方に `--staple`（STAPLE の合議）または `--raw-pred`（予測を整形しない）を加える。
5. **事後解析**：主な結果を見た後に加えた解析で、確認的判定は変えない。
   - `python posthoc_human_as_ai.py`：評価者をモデルに見立てて採点する。次の2つは、これが `$PLAN4_DATA/processed` に保存する合議の値を読むので、先に実行する。
   - `python posthoc_ratio_decomposition.py`：比の変化を分解し、vCDR の算術平均による合議と、評価者を1人ずつ除いた解析を加える。
   - `python posthoc_scatter_only.py`：ばらつき（1.96 SD）だけで比べ直す。
   - `python posthoc_h3a_plateau_sensitivity.py`：Dice の頭打ちの幅を狭めた場合と、評価用データで Dice が最大のチェックポイントを基準にした場合の H3a を求める。
   - `python posthoc_review_reagg.py`：LoA を系統的なずれとばらつきに分け、17 個の確認的検定の区間を広げ、PAPILA の患者背景を集計する。
   - `python posthoc_review_extra.py`：評価者のマスクがほぼ同一の画像を残した解析、検証用の LoA によるチェックポイントの選択、REFUGE での同数票の扱いを変えた解析を行う。学習済みのモデルが要る。`posthoc_review_extra_part2.py` と `posthoc_refuge_parity_fast.py` は、それぞれ2つ目以降と3つ目の部分を速くした版である。
   - リポジトリの直下で `python src/posthoc_brightness.py`：画像の明るさと U-Net の乳頭 Dice の関係を調べる。
6. **精度の見積もり**（データ不要）：`python p4_precision_sim.py` で、H3c の CI の半幅を見積もる。

GPU を使う計算の結果は、ハードウェアとライブラリの版によってわずかに変わることがある。

## 主な結果のファイル

| ファイル | 内容 |
| --- | --- |
| `confirmatory_holm_*` | 確認的検定と Holm 補正後の p |
| `train_log_*` | 学習の記録（1行が1エポック） |
| `h3a_*` | H3a：Dice によるチェックポイントの選択と、vCDR の一致が最良のものとの比較 |
| `h3b_logo_shift_*` | H3b：従来の比較と LOGO でのモデル対人の LoA の比 |
| `h3c_*` | H3c：LoA 差（モデル − 人）と非劣性 |
| `h3d_*`、`h3e_*` | H3d：難しい画像と判定閾値。H3e：MedSAM2 の偏り |
| `per_image_metrics_*`、`rater_vcdr_*` | モデルの画像ごとの指標と、評価者ごとの vCDR |
| `posthoc_*` | 事後解析 |
| `*_staple`、`*_rawpred`、`*_cc`、`*_sensitivity_models_*` | 感度分析 |

## ライセンス

- ソースコード（`src/`、`tests/`）：MIT License（`LICENSE`）
- 解析計画と結果（`analysis_plan.md`、`results/`）：CC BY 4.0（`LICENSE-CC-BY-4.0.md`）
- CC BY 4.0 が及ぶのは、本研究で作ったものだけである。REFUGE、Chákṣu、PAPILA のデータは、各配布元の条件に従う。nnU-Net、MedSAM2、SAM 2、RETFound とその重みは含まず、それぞれのライセンスに従う。
