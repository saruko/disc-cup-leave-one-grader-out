# Leave-one-grader-out evaluation of optic disc and cup segmentation

[日本語版 README](README.ja.md)

This repository holds the code, the frozen analysis plan and the results for a study that asks two questions:

1. Is the Dice coefficient a surrogate for agreement in the vertical cup-to-disc ratio (vCDR)?
2. How should segmentation models be compared with human graders?

For the second question, the study uses a **leave-one-grader-out (LOGO)** comparison. Each grader in turn is left out, and both the left-out grader and the model are compared with the same consensus of the remaining graders. Agreement is the 95% limit of agreement (LoA) of vCDR.

A manuscript describing this work is in preparation. The citation will be added here once it is published.

## Contents

| Path | Contents |
| --- | --- |
| `analysis_plan.md` | Analysis plan (in Japanese), frozen on 2026-12-04 before any model was evaluated on the test data |
| `src/` | Data checks, training, inference, evaluation, statistics and plotting |
| `tests/` | Unit tests on synthetic data (`pytest`) |
| `results/` | Result tables (CSV), including per-image metrics and the vCDR of each grader |

The repository contains no images, masks, model weights, checkpoints or predicted masks. Obtain the data sets and weights from their original sources (see below).

## Frozen analysis plan

The hypotheses (H3a–H3e), margins, decision rules and sensitivity analyses were fixed in `analysis_plan.md` on 2026-12-04. The SHA-256 of the plan text above the heading 「逸脱の記録」 (record of deviations) is:

```
7a16b0932b48d73450c825cca2ec12639b4b65848263e5f7934c282c19cf0b58
```

Text appended under that heading after freezing does not change the hash. Because the hash covers only part of the file, a whole-file hash such as `sha256sum` gives a different value. Check it with:

```bash
cd src
python -c "from p4_config import plan_sha256; print(plan_sha256())"
```

Inference and statistics refuse to run unless the hash matches `PLAN_FROZEN_SHA256` in `src/p4_config.py`. The file is stored with Windows line endings (CRLF), and `.gitattributes` keeps them unchanged on checkout, because the hash depends on them.

There was one deviation from the plan in model training: the decoder learning rate of RETFound-LoRA was raised to 3×10⁻⁴ before any evaluation. The planned model (`retfound_lora_orig`) was evaluated as a sensitivity analysis. The deviation is recorded at the end of `analysis_plan.md`, together with the post hoc analyses that were added after the main results were known.

## Environment

- Python 3.12; tested with PyTorch 2.11.0+cu128 on Windows 11 with one NVIDIA RTX 5080.
- Install the packages in `requirements.txt`.
- MedSAM2 inference needs the `sam2` package bundled with [MedSAM2](https://github.com/bowang-lab/MedSAM2) (commit `332f30d420f1d1b08e2a79b3ae6a602458808383`). Its `MedSAM2_latest.pt` weights and the config `configs/sam2.1_hiera_t512.yaml` are not part of facebookresearch/sam2.

```bash
git clone https://github.com/bowang-lab/MedSAM2.git
pip install "hydra-core>=1.3.2" "iopath>=0.1.10"
SAM2_BUILD_CUDA=0 pip install --no-build-isolation --no-deps -e MedSAM2
```

## Data and weights

Large files live outside the repository, in the folder named by the environment variable `PLAN4_DATA`. The scripts stop if it is not set.

| Item | Source | Place under `$PLAN4_DATA` |
| --- | --- | --- |
| REFUGE (1,200 images, seven graders) | Hugging Face `jiayuanz3/REFUGE` | `raw/refuge/REFUGE.zip` |
| Chákṣu (1,345 images, five graders) | figshare, doi:10.6084/m9.figshare.20123135 | `raw/chaksu/Train.zip`, `raw/chaksu/Test.zip` |
| PAPILA v1.1 (488 images, two graders) | figshare, doi:10.6084/m9.figshare.14798004 | `raw/papila/PAPILA.zip` |
| RETFound weights | Hugging Face `YukunZhou/RETFound_mae_natureCFP` | `weights/RETFound_mae_natureCFP.pth` |
| MedSAM2 weights | Hugging Face `wanglab/MedSAM2` | `weights/MedSAM2_latest.pt` |

Follow the terms of use of each data set and cite the original papers.

## Reproducing the analysis

Run the scripts from `src/` with `PLAN4_DATA` set (PowerShell: `$env:PLAN4_DATA = "D:\data\plan4"`).

```bash
export PLAN4_DATA=/path/to/plan4_data
cd src
```

1. **Data checks.**
   - `python p4_verify_data.py` unpacks the data and writes `results/data_inventory.csv`, `results/excluded_images.csv` and `results/mask_cleaning_counts.csv`. It recomputes the grader-mask quality criteria and stops if the exclusions differ from the lists in `p4_config.py`.
   - `python p4_chaksu_qc.py` checks the Chákṣu grader masks against the hand-drawn contours. It writes `results/chaksu_mask_qc*.csv`.
   - `python -m pytest ../tests` runs the unit tests.
2. **Training** (REFUGE training and validation sets only).
   - U-Net, three seeds of 40 epochs with every epoch saved: `python p4_train.py --model unet --seed 20261129`, then the same with `--seed 20261130` and `--seed 20261131`.
   - RETFound-Frozen: `python p4_train.py --model retfound_frozen`.
   - RETFound-LoRA: `python p4_train.py --model retfound_lora`. The planned version, for the sensitivity analysis, is `--model retfound_lora_orig`.
   - nnU-Net 2D, five folds: `python p4_nnunet.py prepare`, then `python p4_nnunet.py train`.
3. **Inference.** For each `ds` in `chaksu`, `refuge_test` and `papila`:
   - `python p4_predict.py --model unet_all --dataset ds`, which evaluates every U-Net checkpoint for H3a.
   - Repeat with `--model` set to `unet_best`, `retfound_frozen`, `retfound_lora`, `retfound_lora_orig`, `medsam2_auto` and `medsam2_oracle`.
   - `python p4_nnunet.py predict --dataset ds`.
4. **Evaluation, statistics and plots.** For each `ds`:
   - `python p4_eval.py --dataset ds`. Run `papila` before `chaksu`, because the Chákṣu statistics use PAPILA for the within-patient correlation analysis.
   - `python p4_stats.py --dataset ds` writes the main analysis and the complete-case analysis (`*_cc.csv`). It uses 10,000 bootstrap replicates, and confirmatory tests are judged by Holm-adjusted p values.
   - Optionally, `python p4_plot.py --dataset ds` draws diagnostic plots in `figures/`.
   - For the sensitivity analyses, add `--staple` (STAPLE consensus) or `--raw-pred` (no post-processing of predictions) to both `p4_eval.py` and `p4_stats.py`.
5. **Post hoc analyses.** These were added after the main results were known and do not change the confirmatory decisions.
   - `python posthoc_human_as_ai.py` scores each grader as if they were a model. Run it before the next two scripts, which read the consensus values it stores under `$PLAN4_DATA/processed`.
   - `python posthoc_ratio_decomposition.py` decomposes the change in ratio, adds the arithmetic-mean vCDR consensus and removes one grader at a time.
   - `python posthoc_scatter_only.py` repeats the comparison with scatter alone (1.96 SD).
   - `python posthoc_h3a_plateau_sensitivity.py` repeats H3a with narrower Dice plateaus and with the checkpoint that has the highest Dice on the evaluation data.
   - `python posthoc_review_reagg.py` splits the LoA into bias and scatter, widens the intervals of all 17 confirmatory tests and summarises the PAPILA demographics.
   - `python posthoc_review_extra.py` keeps the images with near-identical grader masks, selects checkpoints by validation LoA and changes the handling of tied votes on REFUGE. It needs the trained models. `posthoc_review_extra_part2.py` and `posthoc_refuge_parity_fast.py` are faster versions of its second and third parts.
   - From the repository root, `python src/posthoc_brightness.py` relates image brightness to U-Net disc Dice.
6. **Precision simulation** (no data needed). `python p4_precision_sim.py` gives the expected CI half-width for H3c.

GPU results can differ slightly between hardware and library versions.

## Main result files

| File | Contents |
| --- | --- |
| `confirmatory_holm_*` | The confirmatory tests with Holm-adjusted p values |
| `train_log_*` | Training logs, one row per epoch |
| `h3a_*` | H3a: checkpoint selection by Dice compared with the best vCDR agreement |
| `h3b_logo_shift_*` | H3b: model-to-human LoA ratio in the conventional comparison and in LOGO |
| `h3c_*` | H3c: LoA difference (model minus human) and non-inferiority |
| `h3d_*`, `h3e_*` | H3d: difficult images and decision thresholds. H3e: MedSAM2 bias |
| `per_image_metrics_*`, `rater_vcdr_*` | Per-image metrics of the models and the vCDR of each grader |
| `posthoc_*` | Post hoc analyses |
| `*_staple`, `*_rawpred`, `*_cc`, `*_sensitivity_models_*` | Sensitivity analyses |

## License

- Source code (`src/`, `tests/`): MIT License (`LICENSE`).
- Analysis plan and results (`analysis_plan.md`, `results/`): CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).
- CC BY 4.0 covers only the material created for this study. The REFUGE, Chákṣu and PAPILA data sets remain under their distributors' terms. nnU-Net, MedSAM2, SAM 2, RETFound and their weights are not included and are subject to their own licenses.
