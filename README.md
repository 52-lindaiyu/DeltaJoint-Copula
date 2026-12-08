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

## Data

Use **BatteryLife_Processed v12**, the versioned Zenodo deposit by Tan and colleagues. Download the nine files below from its *Files* section. Keep the archives zipped and preserve their exact names, including the space in `Life labels.zip`. The record also lists verification checksums. [Official v12 data files and checksums](https://zenodo.org/records/21149533) · [Version DOI](https://doi.org/10.5281/zenodo.21149533)

| Role | Files |
|---|---|
| Internal development, cell-level CV and held-out lab evaluation | `MATR.zip`, `Stanford_2.zip`, `Tongji.zip`, `HUST.zip`, `SDU.zip`, `SNL.zip` |
| Frozen external evaluation | `MICH.zip`, `XJTU.zip` |
| Official end-of-life labels for all eight cohorts | `Life labels.zip` |

The default layout below works from the repository root. Create the directories, put all nine ZIPs in `raw/`, then save the JSON block as **`data/raw/01_BatteryLife/paths.json`**. This manifest belongs **one directory above** `raw/`. Its values are relative to the manifest itself.

```text
data/raw/01_BatteryLife/
├── paths.json
└── raw/
    └── (the nine ZIP files listed above)
```

```json
{
  "MATR.zip": "raw/MATR.zip",
  "Stanford_2.zip": "raw/Stanford_2.zip",
  "Tongji.zip": "raw/Tongji.zip",
  "HUST.zip": "raw/HUST.zip",
  "SDU.zip": "raw/SDU.zip",
  "SNL.zip": "raw/SNL.zip",
  "MICH.zip": "raw/MICH.zip",
  "XJTU.zip": "raw/XJTU.zip",
  "Life labels.zip": "raw/Life labels.zip"
}
```

For an external data drive, place the same manifest beside its `raw/` directory. Set `BATTERY_RAW_ROOT` to the absolute path of that `raw/` directory before running Step 1. The release includes no raw data, pretrained weights, or per-run predictions.

## Reproduce the experiments

**1. Build the caches and test the setup.** Step 1 reads the archives and labels and writes `deltajoint_cache.npz`, `deltajoint_external_cache.npz`, and `deltajoint_manifest.json` under `data/cache_008/`. Check the manifest before interpreting any metrics. The following test command additionally exercises real-data, split-integrity and GPU cases:

```sh
python step1_build_cache.py
python -m unittest discover -s tests -p "test_*.py" -v
```

**2. Fit the benchmark.** The first command trains the CV and protocol-group models and scores the frozen CV models on MICH and XJTU. The second trains leave-one-lab-out models. The four disjoint roles are training, early stopping, conformal calibration and outer test. The budget below is in minutes **per batch**, including time already spent on that batch. Increase it on slower machines. After a timeout, repeat the same design and output path with a larger budget to reuse completed jobs.

```sh
python step3_full_benchmark.py --regimes cv,group,external --seeds 42,123,777,2024,3407 --budget-minutes 720 --out-dir data/results_008/stage4_full
python step3_full_benchmark.py --regimes lolo --seeds 42,123,777,2024,3407 --budget-minutes 720 --out-dir data/results_008/stage4_lolo
```

Before continuing, read `stage4_full_results.json` in **both** output directories. Expect `complete: true`, a populated `summary`, and `n_runs: 550` (CV and Group) or `330` (LOLO). The 275 frozen external evaluations reuse the CV fits.

**3. Check the paper’s values.** Save the Python block below as `read_scores.py` in the directory **above** the repository. From the repository root, run `python ../read_scores.py`. It reads the two generated summaries and prints the values to compare with the table above.

```python
import json
from pathlib import Path

results = Path("data/results_008")
def summary(batch, expected):
    obj = json.loads((results / batch / "stage4_full_results.json").read_text(encoding="utf-8"))
    if not obj["complete"] or obj["n_runs"] != expected:
        raise ValueError(f"Incomplete benchmark: {batch}")
    return obj["summary"]["aggregate"]["all_folds"]

main = summary("stage4_full", 550)
lolo = summary("stage4_lolo", 330)
def w90(panel, method):
    return panel["regions"][method]["overall"]["Joint_Winkler90"]

cv = main["cv"]["LGBM_LocalDiff_NLLTreeScale"]["outer_cell"]
logabs = main["cv"]["LGBM_LocalDiff"]["outer_cell"]
group = main["group"]["LGBM_LocalDiff_NLLTreeScale"]["outer_group"]
mich = main["external"]["XGB_LocalDiff_NLLTreeScale"]["MICH/outer_cell"]
print("Table 3 | W90, Energy Score:", round(w90(logabs, "Copula_Global"), 3),
      round(w90(cv, "Copula_Global"), 3), round(cv["probability"]["Energy_Score"], 4))
print("Table 4 | Group W90:", round(w90(group, "Copula_Global"), 3),
      round(w90(group, "Copula_UnitWeighted"), 3))
print("Table 6 | LOLO Norm4:", round(lolo["lolo"]["GatedDeltaNet_LocalDiff"]["outer_cell"]["point"]["Norm4_RMSE"], 4))
print("Table 7 | MICH joint coverage (%):", round(100 * mich["regions"]["Copula_Global"]["overall"]["Joint_PICP90"], 1))
```

**4. Generate diagnostics and empirical figures.** The diagnostic entry point uses the saved fold-2, seed-42 model bundles. The next two steps read the cached data and completed benchmark artifacts for the forensic summaries, ablations, shift diagnostics, and recalibration experiments.

```sh
python step4_xai_and_latency.py
python step7_revision_forensics.py
python step8_revision_experiments.py
python step5_make_figures.py
python make_fig8_revision.py
```

Outputs include the diagnostic and revision JSONs under `data/results_008/stage4_full/` and figures under `figures/`. The manuscript orders its empirical plates as follows:

| Manuscript figure | Generated filename stem |
|---|---|
| 2 | `fig2_data_and_task_landscape` |
| 3 | `fig3_main_benchmark_and_complementarity` |
| 4 | `fig4_conformal_copula_and_neuralscale` |
| 5 | `fig6_cross_lab_lolo_and_external_transfer` |
| 6 | `fig8_revision_ablations_and_recalibration` |
| 7 | `fig5_window_length_and_stress` |
| 8 | `fig7_trackb_xai_mechanisms` |

The final manuscript Figure 1 is the linked PNG at the top of this page. `make_fig1_framework.py` renders an earlier framework layout. For Figure 8(f), the current plotting code reads **CV fold 2** predictions and calibration geometry. The manuscript caption specifies **Group fold 2**. Use that distinction when interpreting the panel.

**5. Export the tables.** Step 6 reads a small p-value audit record alongside the main summary. Generate that input from your own completed batch. Expand the block below, save it as `audit_for_tables.py` in the directory **above** the repository, then run `python ../audit_for_tables.py` from the repository root before calling the exporters.

<details>
<summary>Verify the four p-value columns and write the table-export input (Python)</summary>

This step checks the stored one- and two-sided tests and independently reconstructs their Holm adjustments. It does not regenerate bootstrap samples. The archived paper run has 720 contrasts grouped into 12 Holm families. The script computes the number of checked values rather than assigning the count from the paper.

```python
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

folder = Path("data/results_008/stage4_full")
run = json.loads((folder / "stage4_full_results.json").read_text(encoding="utf-8"))
tests = run["summary"]["tests"]
if not run["complete"] or len(tests) != 720:
    raise ValueError("Expected the complete CV and Group benchmark")
sizes = {"primary_prespecified": 68, "post_audit_exploratory": 64, "fold_sensitivity_nb": 48}
families = defaultdict(list)
for row in tests:
    families[row["subset"], row["panel_role"], row["family"]].append(row)

checked = 0
for (_, _, family), rows in families.items():
    n = sizes[family]
    if len(rows) != n or any(r["holm_family_size"] != n for r in rows):
        raise ValueError(f"Wrong Holm family size: {family}")
    for raw, adj in [("p_raw", "p_holm"), ("p_raw_two_sided", "p_holm_two_sided")]:
        last = 0.0
        for i, r in enumerate(sorted(rows, key=lambda x: x[raw])):
            p, q = r[raw], r[adj]
            if not (isfinite(p) and isfinite(q) and 0 < p <= q <= 1):
                raise ValueError(f"Invalid {raw}/{adj}: {p}, {q}")
            if r["test"] == "cluster_bootstrap" and p < 1 / (r["n_boot"] + 1):
                raise ValueError(f"Bootstrap p below resolution: {p}")
            last = min(1.0, max(last, (n - i) * p))
            if not isclose(q, last, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Holm mismatch: {q} versus {last}")
            checked += 2

if len(families) != 12 or checked != 2880:
    raise ValueError("Incomplete p-value audit")
target = folder / "stage4_audit_results.json"
if target.exists():
    stored = json.loads(target.read_text(encoding="utf-8"))
    if stored["p_value_audit"]["checked"] != checked:
        raise ValueError("Existing audit record differs from this run")
else:
    target.write_text(json.dumps({"p_value_audit": {"checked": checked}}), encoding="utf-8")
print(f"{checked} p-values verified for table export")
```

</details>

```sh
python step6_export_macros.py
python step9_export_supplementary.py
```

Look in `outputs/latex_tables/` for `macros_008.tex`, the seven numerical main tables (Tables 2–8) and supplementary Tables S1–S10 under `tables/`. Main Table 1 is a static symbol glossary. Some exported footnotes contain the original machine details or reference values. For a new timing measurement use the environment recorded by Step 8 for that run.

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
