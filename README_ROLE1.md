# Role 1: data loaders (MIT-BIH, protocol v1)

`data.py` turns MIT-BIH into labeled 256-sample heartbeat windows and gives you
`get_loaders(config)` in the format on slide 2.

## Setup (once)

```bash
pip install wfdb numpy pandas torch pytest
python data.py --download --prepare      # ~100 MB download from PhysioNet, ~10 s to build
python data.py --check                   # prints the split summary and one batch
```

Raw files land in `data/mitdb/`, processed files in `data/processed/v1_full/`. Neither is
committed. A small sample is committed in `data/processed/v1_sample/`, so you can start
without downloading: use `{"mode": "sample"}`.

## Use it

```python
import torch
from data import get_loaders, get_class_counts
from train_eval import fit

config = {"mode": "full"}                 # or {"mode": "sample"} for a quick test
torch.manual_seed(42)
train_loader, val_loader, test_loader = get_loaders(config)
class_counts = get_class_counts(config)   # [normal, abnormal] in the training split

fit(model, train_loader, class_counts, device, checkpoint_path="runs/baseline/last.pt", epochs=1)
```

### Role 3's verified baseline run (`baseline_train.py`)

`configs/role1_data_v1.json` is the loader config file it asks for. Tested and passing:

```bash
python baseline_train.py --loader-file data.py --config configs/role1_data_v1.json \
  --class-counts 51961 15086 --normalization data/processed/v1_full/normalization.json --check-only
```

Drop `--check-only` to run the one-epoch smoke training. `normalization.json` declares
`fit_split: "train"` and `ddof: 0`, which the audit requires.

Config keys (all optional): `data_dir` ("data", relative to the repo), `mode` ("full" or
"sample"), `batch_size` (64), `seed` (42), `num_workers` (0). In sample mode
`val_loader` and `test_loader` are `None`.

## The batch

| Key | Type / shape | Meaning |
|---|---|---|
| `x` | float32 `[B, 1, 256]` | MLII ECG window, z-scored with training mean/std |
| `y` | int64 `[B]` | 0 = normal, 1 = abnormal |
| `beat_id` | list of str | `"record:annotation_sample"`, e.g. `"214:259125"` |
| `record_id` | list of str | e.g. `"214"` |
| `sample_index` | int64 `[B]` | annotation (R-peak) sample in the original record |

## Rules (slide 3)

- MIT-BIH v1.0.0, 360 Hz, lead **MLII selected by name** (record 114 stores it second).
- Window `signal[r-90 : r+166]` around each annotation; incomplete edge windows are skipped.
- Labels: `N` → 0; `L R A a J S V F e j E` → 1; every other symbol is skipped
  (counts per record in `exclusions.json`).
- No filtering or resampling. One population mean/std from all retained training windows.
- Split (slide 15): train 28 records, val 6, test 10; paced records 102, 104, 107, 217
  excluded; 201 and 202 (same patient) both in test. `check_split()` enforces this.

## Numbers (full mode, from the official PhysioNet download)

| Split | Normal | Abnormal | Total | % abnormal |
|---|---:|---:|---:|---:|
| train | 51,961 | 15,086 | 67,047 | 22.5% |
| val | 4,868 | 8,540 | 13,408 | 63.7% |
| test | 17,687 | 2,537 | 20,224 | 12.5% |

**Training class counts for `fit()`: `[51961, 15086]`.**
Normalization: mean = −0.308745 mV, std = 0.491143 mV (`normalization.json`).
Sample mode: 128 normal + 128 abnormal from records 101 and 106 (training records only),
with its own normalization; never report sample results as final.

### Things to know about the split

- **Validation is 64% abnormal**, test is 12.5%. Validation is dominated by bundle branch
  block beats (L 3,948, R 3,503), so use **balanced accuracy**, not plain accuracy.
- **The test set has no L beats** (all LBBB records are in train/val), and E and e occur
  almost only in validation. Results by beat type will be reported with these caveats.

## Files in `data/processed/v1_<mode>/`

`windows.npz` (raw mV windows per split), `manifest.csv` (beat_id, record_id,
sample_index, symbol, label, split; one row per beat, used for leakage checks and error
analysis), `normalization.json`, `class_counts.json`, `exclusions.json`, `data_config.json`.

## Checks

`python -m pytest tests/test_data.py` checks the split for leakage, the batch format,
and that beat IDs match record IDs and sample indices.
