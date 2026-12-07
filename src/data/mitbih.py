"""MIT-BIH fixed-v1 ECG window extraction and PyTorch loading.

The pipeline extracts 256-sample MLII windows at 360 Hz, assigns binary labels
and partitions records by patient. Normalization uses the training windows'
global population mean and standard deviation. Loaders yield float32 windows
[B, 1, 256], int64 labels [B] and record and sample identifiers.

Protocol references: team implementation guide slides 2, 3 and 15.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Protocol version namespaces processed datasets.
PROTOCOL_VERSION = "v1"


# Fixed patient partition for fitting, validation selection and final evaluation.
TRAIN_RECORDS = [101, 106, 108, 111, 112, 114, 115, 116, 119, 122, 123, 124, 200, 203,
                 205, 208, 209, 212, 213, 214, 215, 220, 221, 222, 228, 230, 233, 234]
VAL_RECORDS = [105, 109, 118, 207, 223, 231]
TEST_RECORDS = [100, 103, 113, 117, 121, 201, 202, 210, 219, 232]

# Fixed v1 excludes these pacemaker records.
EXCLUDED_RECORDS = [102, 104, 107, 217]

SPLITS = {"train": TRAIN_RECORDS, "val": VAL_RECORDS, "test": TEST_RECORDS}

# Records 201 and 202 belong to one patient.
SAME_PATIENT_GROUPS = [(201, 202)]

#   N            -> 0, normal beat
#   L, R         -> 1, left / right bundle branch block beats
#   A, a, J, S   -> 1, beats starting above the ventricles (atrial / junctional)
#   V, E         -> 1, beats starting in the ventricles
#   F            -> 1, fusion of a ventricular and a normal beat
#   e, j         -> 1, atrial / junctional escape beats
# Every other code is skipped: "Q" (unclassifiable), "/" and "f" (paced), and
# markers that are not heartbeats at all, such as "+" (rhythm change) or "~"
# (noise). The skipped codes are counted in exclusions.json.
NORMAL_SYMBOLS = {"N"}
ABNORMAL_SYMBOLS = {"L", "R", "A", "a", "J", "S", "V", "F", "e", "j", "E"}

# The window signal[r - 90:r + 166] contains 256 samples around annotated beat r.
PRE_SAMPLES = 90
POST_SAMPLES = 166
WINDOW = PRE_SAMPLES + POST_SAMPLES
FS = 360
LEAD = "MLII"  # Modified limb lead II

# The committed smoke sample uses only training records, with up to 128 beats per class.
SAMPLE_RECORDS = [101, 106]
SAMPLE_PER_LABEL = 128

DEFAULT_CONFIG = {
    "data_dir": "data",     # raw files -> data/mitdb, built files -> data/processed
    "mode": "full",         # "full" = all 44 recordings, "sample" = the small sample
    "batch_size": 64,
    "seed": 42,
    "num_workers": 0,
}


def _cfg(config: dict | None) -> dict:
    """Merge loader defaults and resolve the dataset path."""
    merged = dict(DEFAULT_CONFIG)
    merged.update(config or {})
    if merged["mode"] not in ("full", "sample"):
        raise ValueError('config["mode"] must be "full" or "sample".')

    # Relative dataset paths are rooted at the repository.
    data_dir = Path(merged["data_dir"]).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path(__file__).resolve().parents[2] / data_dir
    merged["data_dir"] = str(data_dir)
    return merged


def _raw_dir(cfg: dict) -> Path:
    """Folder holding the downloaded MIT-BIH files (.hea, .dat, .atr)."""
    return Path(cfg["data_dir"]) / "mitdb"


def _out_dir(cfg: dict) -> Path:
    """Processed directory for the selected mode and protocol."""
    return Path(cfg["data_dir"]) / "processed" / f"{PROTOCOL_VERSION}_{cfg['mode']}"


def download_mitdb(data_dir: str | Path = "data") -> Path:
    """Download MIT-BIH v1.0.0 from PhysioNet (about 100 MB), skipping files we already have.

    Each recording comes as three files: .hea (header: leads, sampling rate),
    .dat (the signal itself) and .atr (the cardiologists' beat annotations).
    """
    import wfdb  # Processed datasets do not require WFDB.

    raw = Path(data_dir) / "mitdb"
    needed = sorted(TRAIN_RECORDS + VAL_RECORDS + TEST_RECORDS)
    missing = [r for r in needed
               if not all((raw / f"{r}.{ext}").exists() for ext in ("hea", "dat", "atr"))]
    if missing:
        raw.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database("mitdb", str(raw), records=[str(r) for r in missing])
    return raw


def load_record(record_id: int, raw_dir: str | Path):
    """Read one recording.

    Returns three things:
      signal  - the MLII lead as a float32 array, in millivolts
      samples - where each annotation sits (sample number, i.e. time x 360)
      symbols - the annotation code at each of those positions ("N", "V", ...)
    """
    import wfdb

    path = str(Path(raw_dir) / str(record_id))
    rec = wfdb.rdrecord(path)

    # Record 114 stores MLII in its second channel.
    if LEAD not in rec.sig_name:
        raise ValueError(f"Record {record_id} has no {LEAD} lead: {rec.sig_name}")
    if rec.fs != FS:
        raise ValueError(f"Record {record_id} is sampled at {rec.fs} Hz, expected {FS}.")
    channel = rec.sig_name.index(LEAD)
    signal = rec.p_signal[:, channel].astype(np.float32)

    ann = wfdb.rdann(path, "atr")
    return signal, np.asarray(ann.sample, dtype=np.int64), list(ann.symbol)


def extract_record(record_id: int, raw_dir: str | Path):
    """Cut a labelled 256-sample window around every usable beat in one recording.

    Returns:
      windows - array [number of beats, 256], raw millivolts (not yet rescaled)
      rows    - one dict per window: beat_id, record_id, sample_index, symbol, label
      log     - what was skipped and why (saved to exclusions.json)
    """
    signal, samples, symbols = load_record(record_id, raw_dir)
    windows, rows = [], []
    skipped_symbols, skipped_boundary = Counter(), Counter()

    for r, sym in zip(samples, symbols):
        if sym in NORMAL_SYMBOLS:
            label = 0
        elif sym in ABNORMAL_SYMBOLS:
            label = 1
        else:
            skipped_symbols[sym] += 1
            continue

        start, end = int(r) - PRE_SAMPLES, int(r) + POST_SAMPLES
        if start < 0 or end > len(signal):
            skipped_boundary[sym] += 1
            continue

        # The beat ID links predictions to their annotated R sample.
        windows.append(signal[start:end])
        rows.append({
            "beat_id": f"{record_id}:{int(r)}",
            "record_id": str(record_id),
            "sample_index": int(r),
            "symbol": sym,
            "label": label,
        })

    arr = np.stack(windows).astype(np.float32) if windows else np.zeros((0, WINDOW), np.float32)
    log = {"skipped_symbols": dict(skipped_symbols), "skipped_boundary": dict(skipped_boundary)}
    return arr, rows, log


def check_split() -> None:
    """Stop with a clear error if the split ever leaks a recording or a patient."""
    seen = {}
    for name, recs in SPLITS.items():
        for r in recs:
            if r in seen:
                raise AssertionError(f"Record {r} is in both {seen[r]} and {name}.")
            if r in EXCLUDED_RECORDS:
                raise AssertionError(f"Excluded record {r} appears in {name}.")
            seen[r] = name
    for group in SAME_PATIENT_GROUPS:
        parts = {seen[r] for r in group}
        if len(parts) != 1:
            raise AssertionError(f"Same-patient records {group} are split across {parts}.")
    if len(seen) + len(EXCLUDED_RECORDS) != 48:
        raise AssertionError("The split does not cover all 48 MIT-BIH records.")


def prepare_data(config: dict | None = None, force: bool = False) -> Path:
    """Build all windows and metadata, save them, and return the output folder.

    If the files already exist they are reused (pass force=True to rebuild).
    In "sample" mode it uses the small committed sample, so no download is needed.

    Files written to data/processed/v1_<mode>/:
      windows.npz         raw-millivolt windows for each split
      manifest.csv        one row per beat: where it came from and its label
      normalization.json  the training mean and standard deviation
      class_counts.json   [normal, abnormal] per split
      exclusions.json     skipped annotation codes and edge beats, per record
      data_config.json    the exact rules used to build all of the above
    """
    cfg = _cfg(config)
    out = _out_dir(cfg)
    if (out / "windows.npz").exists() and not force:
        return out

    check_split()
    raw = _raw_dir(cfg)
    plan = {"train": SAMPLE_RECORDS} if cfg["mode"] == "sample" else SPLITS

    all_windows, manifest, logs = {}, [], {}
    rng = np.random.default_rng(cfg["seed"])   # only used to pick the sample beats

    for split, recs in plan.items():
        parts = []
        for rid in recs:
            w, rows, log = extract_record(rid, raw)
            logs[str(rid)] = log
            for row in rows:
                row["split"] = split
            parts.append((w, rows))
        windows = np.concatenate([p[0] for p in parts])
        rows = [row for p in parts for row in p[1]]

        # Sample each class without replacement, retaining original row order.
        if cfg["mode"] == "sample":
            labels = np.array([row["label"] for row in rows])
            keep = []
            for lab in (0, 1):
                idx = np.flatnonzero(labels == lab)
                if len(idx) == 0:
                    raise ValueError(f"Sample records have no beats with label {lab}.")
                keep.extend(rng.choice(idx, size=min(SAMPLE_PER_LABEL, len(idx)), replace=False))
            keep = np.sort(np.array(keep))
            windows = windows[keep]
            rows = [rows[i] for i in keep]

        all_windows[split] = windows
        manifest.extend(rows)

    # --- Normalization ---------------------------------------------------------
    # Fit one population normalizer across all samples in the training windows.
    train = all_windows["train"].astype(np.float64)
    mean = float(train.mean())
    std = float(max(train.std(ddof=0), 1e-8))   # Guard constant input.

    # --- Class counts per split ------------------------------------------------
    counts = {}
    for split in all_windows:
        labs = [row["label"] for row in manifest if row["split"] == split]
        counts[split] = [labs.count(0), labs.count(1)]
    if 0 in counts["train"]:
        raise ValueError("The training split must contain both classes.")

    # --- Save everything ---------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "windows.npz", **all_windows)

    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["beat_id", "record_id", "sample_index",
                                               "symbol", "label", "split"])
        writer.writeheader()
        writer.writerows(manifest)

    # Record which split supplied the normalization statistics.
    (out / "normalization.json").write_text(json.dumps({
        "mean": mean,
        "std": std,
        "fit_split": "train",
        "ddof": 0,
        "computed_on": "all samples of all retained training windows",
        "units": "mV",
        "mode": cfg["mode"],
        "protocol": PROTOCOL_VERSION,
    }, indent=2))

    (out / "class_counts.json").write_text(json.dumps({
        "order": ["normal", "abnormal"], **counts}, indent=2))

    (out / "exclusions.json").write_text(json.dumps(logs, indent=2))

    (out / "data_config.json").write_text(json.dumps({
        "protocol": PROTOCOL_VERSION,
        "mode": cfg["mode"],
        "lead": LEAD,
        "fs": FS,
        "window": [-PRE_SAMPLES, POST_SAMPLES],
        "normal_symbols": sorted(NORMAL_SYMBOLS),
        "abnormal_symbols": sorted(ABNORMAL_SYMBOLS),
        "splits": SPLITS if cfg["mode"] == "full" else {"train": SAMPLE_RECORDS},
        "excluded_records": EXCLUDED_RECORDS,
        "sample_per_label": SAMPLE_PER_LABEL if cfg["mode"] == "sample" else None,
        "seed": cfg["seed"],
    }, indent=2))
    return out


class ECGBeatDataset(Dataset):
    """Labeled ECG windows normalized with the supplied training statistics.

    Per-beat fields:
      x            float32 tensor [1, 256]  rescaled ECG window
      y            int64 tensor   []        0 = normal, 1 = abnormal
      beat_id      str                      e.g. "214:259125"
      record_id    str                      e.g. "214"
      sample_index int64 tensor   []        position of the beat in the recording

    Batches have x shaped [B, 1, 256] and y shaped [B].
    """

    def __init__(self, windows: np.ndarray, rows: list[dict], mean: float, std: float):
        self.x = torch.from_numpy(((windows - mean) / std).astype(np.float32)).unsqueeze(1)
        self.y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.int64)
        self.sample_index = torch.tensor([int(r["sample_index"]) for r in rows], dtype=torch.int64)
        self.beat_id = [r["beat_id"] for r in rows]
        self.record_id = [str(r["record_id"]) for r in rows]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict:
        return {"x": self.x[i], "y": self.y[i], "beat_id": self.beat_id[i],
                "record_id": self.record_id[i], "sample_index": self.sample_index[i]}


def _load_processed(cfg: dict):
    """Build the processed files if needed, then read them back."""
    out = prepare_data(cfg)
    arrays = np.load(out / "windows.npz")
    with open(out / "manifest.csv", newline="") as f:
        manifest = list(csv.DictReader(f))
    norm = json.loads((out / "normalization.json").read_text())
    return arrays, manifest, norm


def get_datasets(config: dict | None = None) -> dict:
    """Return {"train": dataset, "val": dataset, "test": dataset} (only "train" in sample mode)."""
    cfg = _cfg(config)
    arrays, manifest, norm = _load_processed(cfg)
    datasets = {}
    for split in arrays.files:
        rows = [r for r in manifest if r["split"] == split]
        datasets[split] = ECGBeatDataset(arrays[split], rows, norm["mean"], norm["std"])
    return datasets


def get_loaders(config: dict | None = None):
    """Return PyTorch loaders for the original train, validation and test partition.

    - The training loader shuffles its beats every epoch, using a fixed seed so
      the order is the same on every computer.
    - Validation and test keep their original order, so predictions can be
      matched back to beat IDs easily.
    - No beat is ever dropped (the last batch can simply be smaller than 64).
    - In "sample" mode only training data exists, so val and test are None.
    """
    cfg = _cfg(config)
    datasets = get_datasets(cfg)
    gen = torch.Generator().manual_seed(cfg["seed"])

    def make(split, shuffle):
        if split not in datasets:
            return None
        return DataLoader(datasets[split], batch_size=cfg["batch_size"], shuffle=shuffle,
                          generator=gen if shuffle else None, num_workers=cfg["num_workers"])

    return make("train", True), make("val", False), make("test", False)


def get_class_counts(config: dict | None = None) -> list[int]:
    """Return [normal_count, abnormal_count] from the training split."""
    cfg = _cfg(config)
    out = prepare_data(cfg)
    return json.loads((out / "class_counts.json").read_text())["train"]
