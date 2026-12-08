# DeltaJoint-Copula

**DeltaJoint-Copula: BOL-Free Multi-Target Lithium-Ion Battery Prognostics with Controlled Heteroscedastic Scaling and Unit-Weighted Conformal Calibration**

Feng Han and Shuhao Chen (equal contribution), Hao Zheng, Yiwen Huang, Chengyu Mei, and Chengyi Tu.

How much remaining life can a short battery trace support when its beginning-of-life (BOL) measurements are unavailable? This repository estimates four targets from 5–20 consecutive cycles and calibrates simultaneous prediction intervals for battery screening.

[Method](#method) · [Main results](#main-results) · [Quickstart](#quickstart) · [Data](#data) · [Reproduce the experiments](#reproduce-the-experiments) · [Files and citation](#files-and-citation)

[![DeltaJoint-Copula converts partial charge and discharge traces into four predictions and unit-weighted conformal intervals. A held-out cell illustrates how a low remaining-life bound triggers bench testing.](assets/framework.png)](assets/framework.png)

*Figure 1 from the manuscript. Click to enlarge. For the illustrated MATR cell, the model predicts 253 cycles of remaining life. The calibrated lower bound is 109 cycles, below the 150-cycle screening threshold, so the cell is referred for bench testing.*

## Method

1. **Read a local window.** Each cycle supplies partial charge and discharge traces on a 32-point grid spanning 15–55% of nominal capacity. The input window spans 5, 10, 15, or 20 consecutive cycles. It uses local measurements and nameplate specifications without a beginning-of-life trace.
2. **Estimate four targets and their scales.** The outputs are capacity state of health, a nameplate-normalized discharged-energy index, capacity change 50 cycles ahead, and remaining useful life (learned on the `log1p` scale). Freezing the boosted-tree point predictions lets us test how much the scale estimator alone changes the prediction intervals. The benchmark also includes recurrent, transformer, gated-delta, and MLP models.
3. **Calibrate and screen.** Validation residuals define a rank map for each target. Unit weighting limits the influence of cells or protocols that contribute many windows. Separate calibration units set a common cutoff on the maximum observed rank. The nominal 90% target is simultaneous coverage. External cohorts are evaluated separately to measure loss of coverage under shift.

## Main results

The study retained 721 of 752 catalogued cells across eight cohorts, with 477,945 retained cycles. Six laboratories contributed 626 eligible internal cells. MICH and XJTU supplied 95 external cells.

| Paper | Evaluation unit and aggregation | Comparison or metric | Reported value |
|---|---|---|---|
| Table 3 | Six-lab CV, one held-out anchor per cell, 5 folds × 5 seeds | LightGBM with global copula calibration, W90 for LogAbs → Fisher-scored NLL tree scale | 1.564 → **1.402** |
| Table 3 | Same CV panel and repeats, complete four-target outcomes | Energy Score for the NLL tree scale model | **0.3244** |
| Table 4 | Four-lab protocol holdout, one anchor per held-out protocol group, 160 eligible groups, 5 folds × 5 seeds | LightGBM NLL tree scale, W90 for global → unit-weighted copula | 2.600 → **2.493** |
| Table 6 | Leave one of six labs out, one anchor per cell, labs equally weighted, 5 seeds | GatedDeltaNet four-target normalized error (Norm4) | **1.1027** |
| Table 7 | External MICH, 40 pouch cells, one anchor per cell, 25 frozen CV fits per configuration | XGBoost NLL tree scale, global copula joint coverage at nominal 90% | **8.9%** |

W90 averages coordinate-wise interval scores after division by each training-target standard deviation. It penalizes both interval width and misses. Energy Score uses complete four-target vectors in training-standard-deviation units. Norm4 is the root mean square of the four standardized RMSEs. Lower is better for all three scores. The external MICH result illustrates why the internal nominal coverage should not be assumed for a new cohort.

These are manuscript values checked against the authors’ saved aggregate outputs, rounded as in the tables. The checks below distinguish this comparison from retraining and from recomputing scores from individual predictions.

## Quickstart

Run commands from the repository root, the directory containing `README.md`. Use a virtual environment. On Windows with the Python launcher:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install the public dependencies and run the smoke test:

```sh
python -m pip install -r requirements.txt
python verify_quickstart.py
```

The final line begins **`ALL QUICKSTART CHECKS PASSED`**. This example uses synthetic inputs and freshly initialized networks. It checks parameter counts, a four-target forward pass, an energy-integration fixture, the tree-scale derivative, and conformal behavior including abstention on an unseen lab. It requires no battery downloads or trained weights and can run on CPU.

**Verification scope.** A local CPU check passed the synthetic Quickstart on Windows with Python 3.13.3 and PyTorch 2.13.0+cpu using preinstalled scientific packages. The test machine could not fetch the optional test runner `pytest` listed in the public requirements. The existing regression suite uses Python’s `unittest`. With the archived caches, the full suite was exercised but did not pass on that CPU build. The complete training benchmark was not repeated for this release.

**Reference training environment.** The manuscript records Python 3.10.16, NumPy 1.26.4, LightGBM 4.6.0, XGBoost 1.6.1 and PyTorch 2.0.0+cu118 on an RTX 4070 Laptop GPU. The public [requirements file](requirements.txt) selects newer PyTorch and XGBoost versions. Installing it does not recreate that historical environment. For a reference-version comparison use a separate Python 3.10.16 environment, install the recorded package versions and the remaining dependencies there, and choose the matching CUDA 11.8 PyTorch build. See the v2.0.0 section of the [official installation archive](https://pytorch.org/get-started/previous-versions/). The paper does not provide a lockfile for all transitive packages. Full neural training and GPU-specific tests require CUDA-enabled PyTorch and a compatible GPU. Confirm the active build before starting a long run:

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Files and citation

| Location | Purpose |
|---|---|
| [src/](src/) | Window construction, point and scale estimators, conformal calibration, independent-unit splits and statistical tests |
| [verify_quickstart.py](verify_quickstart.py) · [tests/](tests/) | Synthetic smoke test and the data- and hardware-dependent regression suite |
| [step1_build_cache.py](step1_build_cache.py) · [step3_full_benchmark.py](step3_full_benchmark.py) | Public data ingestion, fitting and external evaluation |
| [step4_xai_and_latency.py](step4_xai_and_latency.py) · [step8_revision_experiments.py](step8_revision_experiments.py) | Diagnostics, timing and follow-up experiments |
| [assets/framework.png](assets/framework.png) | Display copy of the author-supplied final manuscript Figure 1 |

The public table-export instructions were tested on the archived inputs. All 17 numerical tables matched the manuscript table values. The supplementary master TeX retains older author metadata. Refer to the citation below for the final author list.

**Manuscript citation.** Feng Han, Shuhao Chen, Hao Zheng, Yiwen Huang, Chengyu Mei, and Chengyi Tu. *DeltaJoint-Copula: BOL-Free Multi-Target Lithium-Ion Battery Prognostics with Controlled Heteroscedastic Scaling and Unit-Weighted Conformal Calibration*. Manuscript. Cite the versioned BatteryLife deposit separately when using the data.

The code is distributed under the [MIT License](LICENSE). The external battery data are distributed by their respective providers.
