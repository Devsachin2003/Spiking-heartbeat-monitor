# Reproducibility

Create a Python 3.12 virtual environment with `python -m venv .venv` and activate it. Use `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Install dependencies with `python -m pip install -r requirements.txt`. For GPU training and profiling, install `torch==2.11.0` from the PyTorch CUDA 12.8 wheel index before installing the requirements. The verified environment used Windows, Python 3.12.10, PyTorch 2.11.0+cu128, snnTorch 1.0.0, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1 and WFDB 4.3.1. Evaluation and verification support CPU.

Supply the MIT-BIH `.hea`, `.dat` and `.atr` files in `data/mitdb/` or run `python -m src.cli prepare --download` to retrieve them from PhysioNet. `prepare` builds the v1 windows and manifest. To keep data separately, add `--data-dir PATH` to each data-dependent command and place `mitdb/` under that path. Keep outputs in fresh directories. `prepare --mode sample` uses the small training-only sample included in the submission.

## Verify and replay the packaged fits

```bash
python -m src.cli prepare
python -m src.cli reproduce --protocol
python -m pytest -q
python -m src.cli evaluate --fold 0 --seed 42 --models optimized_ann accuracy_snn efficiency_snn original_ann original_snn --output runs/reference
python -m src.cli profile --output runs/profile.json
python -m src.cli errors --evaluation runs/reference --models optimized_ann accuracy_snn efficiency_snn original_ann original_snn --output runs/errors
python -m src.cli waveform --record 101 --sample 396 --output runs/101-396.csv
```

The three full-development fits are stored in `results/models/` with their recipes, training normalizers and checkpoint hashes. Verification strictly loads them, the five matched-fold fits and the two historical fits. With `--protocol`, it regenerates the frozen allocation and compares principal logits within `atol=1e-6, rtol=1e-6` on 58 development training beats. It requires identical class predictions.

Development `evaluate` uses the five matched fold-0, seed-42 checkpoints packaged in `results/study/checkpoints/`. Its output contains patient-disjoint predictions, confusion matrices, classification scores and patient- and subtype-level results. The profile uses 128 preselected beats in this same fold, including 64 per binary class. `errors` consumes a generated evaluation directory and aligns predictions by beat identifier, record, sample, subtype and true label before tabulating errors. `waveform` retrieves the original 256-sample MLII window.

## Load the original historical fits

The `original_ann` and `original_snn` development controls were refitted for the matched five-epoch protocol. The historical test results came from the original 67,047-beat training partition, train-only global normalization, and epoch-1 checkpoints selected by validation balanced accuracy. Those checkpoints used CPU inference with batch size 64 and distinct software environments. The three selected models used 80,455 development beats, a fixed fifth epoch, and GPU inference. Both selected SNNs used bandpass preprocessing. The window archive hashes differ across the historical and selected fits. The saved test exports share all 20,224 beat identities and labels. These comparisons describe fitted pipelines on a previously inspected cohort. [Historical checkpoint metadata](../results/models/historical_baselines.json) · [Comparison provenance](../results/study/statistics/evidence.json)

The historical loader returns the original model and its metadata. Its input is a standardized float32 tensor of shape `[batch, 1, 256]`. The example uses a synthetic window in millivolts and the archived normalizer.

```python
import torch
from src.checkpoints import load_historical

window_mv = torch.zeros(1, 1, 256)
for name in ("original_ann", "original_snn"):
    model, metadata = load_historical(name)
    norm = metadata["normalization"]
    window = (window_mv - norm["mean"]) / norm["std"]
    with torch.inference_mode():
        print(name, model(window)["logits"])
```

## Train and regenerate other cells

```bash
python -m src.cli train --model efficiency_snn --fold 1 --seed 43 --smoke --output runs/smoke-f1-s43/efficiency_snn
python -m src.cli evaluate --models efficiency_snn --fold 1 --seed 43 --fits runs/smoke-f1-s43 --limit 12 --output runs/smoke-eval-f1-s43
python -m src.cli train --trial frozen-seed42-fold0/snn_bins --fold 0 --seed 42 --smoke --output runs/replay-ordered-smoke
```

Use the same `--model` option for `optimized_ann`, `accuracy_snn`, `original_ann` and `original_snn`. Each matched fold fit writes its own predictions and metrics. `--fits` takes the parent directory with a subdirectory per named model. The loader verifies fold membership, run metadata and checkpoint hashes. Remove `--smoke` and `--limit` to fit and score a complete fold. Omit `--fold` to fit a principal model on all development patients using its fixed seed and epoch budget. A training smoke runs one epoch on two mini-batches.

For an ablation, use a frozen-development key from `trials.json.gz` with the recorded fold and seed. Training re-executes the recipe and creates new weights. Exact checkpoint replay uses the five supplied reference weights. A fresh fit can vary numerically across devices or software versions.

The preliminary bias-free and residual-encoding results come from `04-screen/snn_no_bias` and `06-residual/snn_residual`. The last-reference comparison used `03-controls/snn`. Their preliminary validation records were 101, 106, 111, 115, 124, 200, 205, 209, 213, 220 and 230 (19,096 normal and 6,297 abnormal beats). The complementary 23 development records supplied 37,733 normal and 17,329 abnormal training beats and the normalization statistics. The runs used seed 42, Adam at 0.0003, batch size 1,024 and a five-epoch budget. They selected maximum validation balanced accuracy with the earliest epoch on ties. All three selected epoch 5. The catalogue preserves their original splits, recipes, metrics and provenance. The report's preliminary results can be checked there. The submitted `train --trial` workflow replays frozen development runs.

## Evidence

| File | Content |
| --- | --- |
| `results/study/comparison.json` | Matched development scores by model, fold and seed, with pooled subtype counts and recall |
| `results/study/trials.json.gz` | 118 completed development cells, including preprocessing, training and model settings, metrics, activity and source fingerprints |
| `results/study/efficiency.json` | Measured CUDA profiles on the common cohort, with analytical operation counts and spike activity |
| `results/study/intervals.json` | Paired patient-bootstrap intervals for model and ablation comparisons |
| `results/study/publication_verification.json` | Verification record for the original standalone export |

`reproduce` checks the packaged weights and published comparisons against the trial catalogue, then recomputes the fold means and pooled subtype recall. It also reproduces the PDF's efficiency-versus-accuracy development intervals. For each training seed it resamples the patients of each validation fold with replacement using 2,000 paired draws at seed 31415. It pools the resampled confusion counts before calculating recall and balanced-accuracy differences. This reproduces the pre-existing intervals directly from the saved per-record counts.

## Reproduce the final statistical analysis

```bash
python -m src.statistics --output runs/statistics
python -m src.statistical_figures --data runs/statistics --output runs/statistical-figures
```

These CPU commands use one compressed table of the five models' saved decisions and abnormal-class scores, with beat identities, truth labels, subtypes and patient groups stored once. They also read the tracked development comparison, profiling evidence, frozen protocol and development patient subtype counts. The analysis verifies their fingerprints and the published locked metrics. It runs from a clean export using NumPy and Matplotlib from `requirements.txt`. It uses neither checkpoints nor raw ECG. The full-precision report tables and source provenance are under `results/study/statistics/`. Output directories should be fresh. The generated tables, curves and PNG/PDF/SVG figures can stay local under `runs/`.

The analysis retains the saved argmax decisions. ROC-AUC and average precision group tied probabilities, Brier score uses the mean squared probability error, and calibration uses ten equal-width bins with count-weighted absolute calibration error. The 95% percentile intervals use 10,000 common whole-patient bootstrap draws at seed 20261207, with undefined replicates excluded from each statistic. Records 201 and 202 form one patient. Patient-macro recall uses nine patients. Macro specificity and balanced accuracy use eight because record 232 has no normal beats. Cohort shift uses half-L1 total variation and base-2 Jensen–Shannon divergence with aligned categories and no pseudocounts. Subtype standardization uses shared support. These are descriptive comparisons of fitted pipelines on a previously inspected locked cohort.

| Figure in the final report | Generated PDF |
| --- | --- |
| 1. Development versus reserved test | `figure_01_development_vs_locked.pdf` |
| 2. Class prevalence and abnormal subtypes | `figure_04_distribution_shift.pdf` |
| 3. ROC and precision–recall | `figure_08_roc_and_precision_recall.pdf` |

The same command generates all 12 research figures. The compact beat-type composition and recall figure (`figure_11_beat_type_shift_and_recall`) and the patient recall figure (`figure_12_patient_recall_by_support`) are available as PDF, PNG, and SVG. The PDF below is the submitted report. The repository reproduces its three figures and supporting tables. [Final report](CS525%20Report.pdf)
