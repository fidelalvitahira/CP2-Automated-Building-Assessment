# Automated Building Assessment using Computer Vision

Capstone Project 2 · Fidela Alvitahira (23135742) · Bachelor of Computer Science (Hons), Sunway University

Code for the final pipeline in the CP2 report: **photograph → segmentation (crack, spalling, corrosion staining) →
severity measurement → 0–7 condition rating → Building Condition Index (BCI)**.

The final model is a U-Net with a MobileNetV2 encoder, trained at 768 × 768 px with stronger augmentation, balanced
sampling and a crack threshold tuned on validation (run folder `full_aug_bal_img768`).

## Contents

```
CP2_Automated_Building_Assessment_Fidela_23135742.ipynb   main notebook: runs the final pipeline section by section
building_assessment/      the pipeline code, one module per stage
  config.py               settings of the final model, constants, device, shared Context object
  io_utils.py             image reading/writing, unzipping, prefetching, portable result paths
  data.py                 find and index CRACK500, CODEBRIM, SDNET2018, Wall Crack; leakage-safe splits
  sam_labels.py           SAM pixel masks from the CODEBRIM bounding boxes, mask audit
  datasets.py             augmentation, on-disk image cache, Dataset class, data loaders, balanced sampling
  training.py             U-Net / U-Net++, loss, resumable training, prediction, crack threshold, evaluation
  metrics.py              IoU / Dice / precision / recall, bootstrap CIs, paired bootstrap, tolerant crack F1, kappa, AUC
  severity.py             post-processing, crack width / length, area ratios, quantile thresholds, ratings, BCI
  analysis.py             SDNET2018 test, monotonicity, weight sensitivity, case studies, timing, human-rating study
  viz.py                  overlays and report figures
tests/                    unit tests and an end-to-end smoke test on synthetic images
requirements.txt          Python dependencies
results/
  full_aug_bal_img768/    saved outputs of the final model (the numbers in the report)
  proposal_full/          saved outputs of the CP1 baseline (seeds 42, 43, 44), used by Section 6.3 of the
                          notebook for the final-vs-baseline comparison (Table 4.1)
```

`final_vs_baseline.csv` holds the paired comparison of the final model with the baseline (Table 4.1).
`codebrim_box_eval_val.json` holds the validation crack-box F1 used in the selection score of the optimisation study
(Section 3.3.5); `seed_variability_summary.csv` in `proposal_full/` gives the baseline's mean ± sd over three seeds.

Each results folder holds the files the report's numbers come from: `summary.json` (every headline number with its
95% CI), `findings_digest.md` (the main results as sentences), `segmentation_results.csv` and `segmentation_ci.csv`
(test metrics), `paired_model_comparison.csv`, `rating_thresholds.json`, `test_severity_ratings_bci.csv`,
`human_agreement.json` (engineer study; raters are anonymised as rater_1–rater_3), `sdnet_external_summary.json`,
`codebrim_box_eval.json`, `inference_time.csv`, the training histories (`history_*.csv`) and the per-image confusion
matrices (`per_image_confusion.npz`). File paths inside the results are relative to the data or project folder.
Model checkpoints (about 5 GB) are not included.

## Setup

1. Python 3.10 or later and an NVIDIA GPU.
2. Install PyTorch for the GPU first, for example
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, then
   `pip install -r requirements.txt`.
3. Put the extracted datasets in a `data/` folder next to the notebook (folder names containing CRACK500, CODEBRIM,
   SDNET2018 and Wall Crack), or point the environment variable `BA_DATA_DIR` to them. The datasets are not
   included: CODEBRIM may not be redistributed (non-commercial research use only; Mundt et al., CVPR 2019).

## Running it

Open the notebook and **Run All**. Caches, checkpoints, results and figures are written to
`CP2_BuildingAssessment/` next to the notebook (or to `BA_PROJECT_DIR` if set); the results go to
`CP2_BuildingAssessment/results/full_aug_bal_img768/`.

Training both models takes about 1.5–2 hours on an RTX 5080. Checkpoints are saved after every epoch, so an
interrupted run resumes, and when trained checkpoints already exist the notebook loads them and only runs the
evaluation (about 7 minutes). If the data loader hangs, set `BA_WORKERS=0`.

## Tests (no GPU needed)

```
python -m tests.test_core             # unit tests
python -m tests.test_pipeline_smoke   # end-to-end run on synthetic images (CPU)
```
