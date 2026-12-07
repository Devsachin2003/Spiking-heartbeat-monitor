# Reproducibility

Create a Python 3.12 virtual environment and install `requirements.txt`. For the verified GPU configuration, install `torch==2.11.0` from the PyTorch CUDA 12.8 wheel index before installing the requirements. The isolated run used Windows, Python 3.12.10, PyTorch 2.11.0+cu128, snnTorch 1.0.0, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1 and WFDB 4.3.1. CPU supports evaluation and verification. The trainer and the synchronized profiling command use CUDA.

Supply the MIT-BIH `.hea`, `.dat` and `.atr` files in `data/mitdb/` or run `python -m src.cli prepare --download` to retrieve them from PhysioNet. `prepare` builds the v1 windows and manifest. To keep data separately, add `--data-dir PATH` to each data-dependent command and place `mitdb/` under that path. Keep outputs in fresh directories. `prepare --mode sample` uses the small training-only sample included in the submission.

## Verify and replay the packaged fits

```bash
python -m src.cli prepare
python -m src.cli reproduce --protocol
python -m pytest -q
python -m src.cli evaluate --fold 0 --seed 42 --models optimized_ann accuracy_snn efficiency_snn original_ann original_snn --output runs/reference
python -m src.cli profile --output runs/profile.json
python -m src.cli errors --evaluation runs/reference --output runs/errors
python -m src.cli waveform --record 101 --sample 396 --output runs/101-396.csv
```

The three full-development fits are stored in `results/models/` with their recipes, training normalizers and checkpoint hashes. Verification reloads these fits and uses 58 development beats to compare logits within `atol=1e-6, rtol=1e-6` and require identical class predictions. These beats were in the full-development training cohort, so this check establishes numerical parity.

Development `evaluate` uses the five matched fold-0, seed-42 checkpoints packaged in `results/study/checkpoints/`. Its output contains patient-disjoint predictions, confusion matrices, classification scores and patient- and subtype-level results. The profile uses 128 preselected beats in this same fold, including 64 per binary class. `errors` consumes a generated evaluation directory and aligns predictions by beat identifier, record, sample, subtype and true label before tabulating errors. `waveform` retrieves the original 256-sample MLII window.

## Train and regenerate other cells

```bash
python -m src.cli train --model efficiency_snn --fold 0 --seed 42 --smoke --output runs/smoke
python -m src.cli train --model efficiency_snn --fold 1 --seed 43 --output runs/refit-f1-s43/efficiency_snn
python -m src.cli evaluate --models efficiency_snn --fold 1 --seed 43 --fits runs/refit-f1-s43 --output runs/eval-f1-s43
python -m src.cli train --trial opt-02-bandpass-s42-f0/snn_bins --fold 0 --seed 42 --output runs/replay-bandpass
```

Use the same `--model` option for `optimized_ann`, `accuracy_snn`, `original_ann` and `original_snn`. Each fit writes its own predictions and metrics. `--fits` takes the parent directory with a subdirectory per named model. The loader verifies fold membership, run metadata and checkpoint hashes. Omit `--fold` to refit a principal model on all development patients using its fixed seed and epoch budget. `--smoke` runs one epoch on two batches to check execution.

For an ablation, use a frozen-development key from `trials.json.gz` with the recorded fold and seed. Training re-executes the recipe and creates new weights. Exact checkpoint replay uses the five supplied reference weights. A fresh fit can vary numerically across devices or software versions.

## Evidence

| File | Content |
| --- | --- |
| `results/study/comparison.json` | Matched development scores by model, fold and seed, with pooled subtype counts and recall |
| `results/study/trials.json.gz` | 118 completed development cells, including preprocessing, training and model settings, metrics, activity and source fingerprints |
| `results/study/efficiency.json` | Measured CUDA profiles on the common cohort, with analytical operation counts and spike activity |
| `results/study/intervals.json` | Paired patient-bootstrap intervals for model and ablation comparisons |
| `results/study/publication_verification.json` | Verification record for the submission |

`reproduce` checks published comparisons against the trial catalogue, verifies the class counts and confusion-derived metrics, recomputes the fold means and pooled subtype recall, and checks the packaged weights. Development predictions can be regenerated from a saved fit or a fresh training run. The earlier screening trials in the catalogue are descriptive.

## Reproduce the final statistical analysis

```bash
python -m src.statistics --output runs/statistics
python -m src.statistical_figures --data runs/statistics --output runs/statistical-figures
```

These CPU commands use one compressed table of the five models' saved decisions and abnormal-class scores, with beat identities, truth labels, subtypes and patient groups stored once. They also read the tracked development comparison, profiling evidence, frozen protocol and development patient subtype counts. The analysis verifies their fingerprints and the published locked metrics. It runs from a clean export using NumPy and Matplotlib from `requirements.txt`. It uses neither checkpoints nor raw ECG. The full-precision report tables and source provenance are under `results/study/statistics/`. Output directories should be fresh. The generated tables, curves and PNG/PDF/SVG figures can stay local under `runs/`.

The analysis retains the saved argmax decisions. ROC-AUC and average precision group tied probabilities, Brier score uses the mean squared probability error, and calibration uses ten equal-width bins with count-weighted absolute calibration error. The 95% percentile intervals use 10,000 common whole-patient bootstrap draws at seed 20261207, with undefined replicates excluded from each statistic. Records 201 and 202 form one patient. Patient-macro recall uses nine patients. Macro specificity and balanced accuracy use eight because record 232 has no normal beats. Cohort shift uses half-L1 total variation and base-2 Jensen–Shannon divergence with aligned categories and no pseudocounts. Subtype standardization uses shared support. These are descriptive comparisons of fitted pipelines on a previously inspected locked cohort.
