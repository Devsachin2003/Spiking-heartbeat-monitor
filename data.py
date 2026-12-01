"""
data.py - Role 1: turning the MIT-BIH heart recordings into training data
=========================================================================

What this file does, in plain words
-----------------------------------
The MIT-BIH Arrhythmia Database contains 48 half-hour ECG (heart) recordings.
Cardiologists marked every heartbeat in them with a letter: "N" for a normal
beat, "V" for a ventricular beat, "A" for an early atrial beat, and so on.

Our models cannot read a 30-minute recording directly. They need many small,
equally sized examples. So this file:

  1. downloads the recordings (once),
  2. cuts a short window of 256 samples (about 0.71 seconds) around every
     marked heartbeat,
  3. gives each window a label: 0 = normal, 1 = abnormal,
  4. puts each recording into the train, validation or test group
     (by patient, so no person appears in two groups),
  5. rescales the numbers so they are centred on 0 with a spread of 1,
  6. hands the windows to PyTorch in batches of 64.

Everything follows the team implementation guide ("fixed v1" protocol):
slide 2 (the batch format), slide 3 (the data rules) and slide 15 (the split).

How teammates use it
--------------------
    from data import get_loaders, get_class_counts

    train_loader, val_loader, test_loader = get_loaders({"mode": "full"})
    class_counts = get_class_counts({"mode": "full"})      # [normal, abnormal]

    for batch in train_loader:
        batch["x"]   # float32 tensor [64, 1, 256]: the ECG windows
        batch["y"]   # int64 tensor  [64]: 0 = normal, 1 = abnormal
        ...

How to run it from a terminal
-----------------------------
    python data.py --download --prepare   # first time: download + build
    python data.py --check                # print a summary and one batch
    python data.py --mode sample --check  # same, using the small shared sample
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Bump this if the rules below ever change, so old and new results are never mixed.
PROTOCOL_VERSION = "v1"


# ===========================================================================
# 1. The fixed rules from the team guide
# ===========================================================================

# --- Which recordings go where (slide 15) -----------------------------------
# The split is by PATIENT: a model is always tested on people it never saw
# while learning. Validation is used to pick the best model settings; test is
# only used once, at the very end.
TRAIN_RECORDS = [101, 106, 108, 111, 112, 114, 115, 116, 119, 122, 123, 124, 200, 203,
                 205, 208, 209, 212, 213, 214, 215, 220, 221, 222, 228, 230, 233, 234]
VAL_RECORDS = [105, 109, 118, 207, 223, 231]
TEST_RECORDS = [100, 103, 113, 117, 121, 201, 202, 210, 219, 232]

# These four recordings come from patients with pacemakers. Paced beats look
# very different, so v1 leaves them out entirely.
EXCLUDED_RECORDS = [102, 104, 107, 217]

SPLITS = {"train": TRAIN_RECORDS, "val": VAL_RECORDS, "test": TEST_RECORDS}

# Records 201 and 202 were recorded from the same person. They must stay in the
# same group, otherwise the model could be tested on someone it already knows.
SAME_PATIENT_GROUPS = [(201, 202)]

# --- How beats are labelled (slide 3) ---------------------------------------
# Each heartbeat in MIT-BIH carries a one-letter code from the cardiologists.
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
LABEL_NAMES = {0: "normal", 1: "abnormal"}

# --- How each window is cut (slide 3) ---------------------------------------
# For a beat marked at sample r we take signal[r - 90 : r + 166]:
# 90 samples (0.25 s) before the peak and 166 samples (0.46 s) after it,
# 256 samples in total. That covers the P wave, the QRS spike and the T wave.
PRE_SAMPLES = 90
POST_SAMPLES = 166
WINDOW = PRE_SAMPLES + POST_SAMPLES      # 256
FS = 360                                # MIT-BIH is recorded at 360 samples per second
LEAD = "MLII"                           # we use one ECG lead, the "modified limb lead II"

# --- The small shared sample (slide 5 notes) --------------------------------
# A tiny, balanced set so teammates can test their code before downloading
# anything: up to 128 normal + 128 abnormal beats, taken from two TRAINING
# records only (so it can never leak validation or test patients).
SAMPLE_RECORDS = [101, 106]
SAMPLE_PER_LABEL = 128

# Settings anyone can override by passing a dict to get_loaders(config).
DEFAULT_CONFIG = {
    "data_dir": "data",     # raw files -> data/mitdb, built files -> data/processed
    "mode": "full",         # "full" = all 44 recordings, "sample" = the small sample
    "batch_size": 64,
    "seed": 42,             # makes the training shuffle repeatable
    "num_workers": 0,       # 0 = load in the main process (simplest, reproducible)
}


def _cfg(config: dict | None) -> dict:
    """Fill in any missing settings with the defaults and tidy up the data path."""
    merged = dict(DEFAULT_CONFIG)
    merged.update(config or {})
    if merged["mode"] not in ("full", "sample"):
        raise ValueError('config["mode"] must be "full" or "sample".')

    # A relative data_dir is read relative to this file (the repo folder), not
    # to wherever the caller happens to be. That way a notebook inside
    # notebooks/ or a script run from another folder still finds the data.
    data_dir = Path(merged["data_dir"]).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path(__file__).resolve().parent / data_dir
    merged["data_dir"] = str(data_dir)
    return merged


def _raw_dir(cfg: dict) -> Path:
    """Folder holding the downloaded MIT-BIH files (.hea, .dat, .atr)."""
    return Path(cfg["data_dir"]) / "mitdb"


def _out_dir(cfg: dict) -> Path:
    """Folder holding our built files, e.g. data/processed/v1_full."""
    return Path(cfg["data_dir"]) / "processed" / f"{PROTOCOL_VERSION}_{cfg['mode']}"


# ===========================================================================
# 2. Downloading and reading one recording
# ===========================================================================

def download_mitdb(data_dir: str | Path = "data") -> Path:
    """Download MIT-BIH v1.0.0 from PhysioNet (about 100 MB), skipping files we already have.

    Each recording comes as three files: .hea (header: leads, sampling rate),
    .dat (the signal itself) and .atr (the cardiologists' beat annotations).
    """
    import wfdb  # imported here so the rest of the file works even without wfdb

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

    # Choose the lead by NAME, never by position: most records store MLII
    # first, but record 114 stores it second.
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
        # 1) Decide the label, or skip annotations that are not N / abnormal beats.
        if sym in NORMAL_SYMBOLS:
            label = 0
        elif sym in ABNORMAL_SYMBOLS:
            label = 1
        else:
            skipped_symbols[sym] += 1
            continue

        # 2) Skip beats too close to the start or end for a full window.
        start, end = int(r) - PRE_SAMPLES, int(r) + POST_SAMPLES
        if start < 0 or end > len(signal):
            skipped_boundary[sym] += 1
            continue

        # 3) Keep the window and remember exactly where it came from.
        #    beat_id ("214:259125") lets anyone trace a prediction back to the
        #    original recording, which the error analysis relies on.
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


# ===========================================================================
# 3. Building the processed dataset (runs once, then the files are reused)
# ===========================================================================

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
        # Cut windows from every recording in this split.
        parts = []
        for rid in recs:
            w, rows, log = extract_record(rid, raw)
            logs[str(rid)] = log
            for row in rows:
                row["split"] = split
            parts.append((w, rows))
        windows = np.concatenate([p[0] for p in parts])
        rows = [row for p in parts for row in p[1]]

        # Sample mode: keep at most 128 beats of each label, chosen at random
        # (with a fixed seed, so everyone gets the same 256 beats).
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
    # One mean and one standard deviation for the whole dataset, measured on the
    # TRAINING windows only (every sample of every training window together).
    # Validation and test are rescaled with these same two numbers, so the
    # model never "sees" anything about the held-out patients in advance.
    # ddof=0 means the plain population standard deviation (divide by N).
    train = all_windows["train"].astype(np.float64)
    mean = float(train.mean())
    std = float(max(train.std(ddof=0), 1e-8))   # the floor only guards against division by 0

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

    # fit_split and ddof are stated explicitly because Role 3's data audit
    # (baseline_train.py) checks them before training.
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


# ===========================================================================
# 4. Handing the data to PyTorch
# ===========================================================================

class ECGBeatDataset(Dataset):
    """A list of heartbeats that PyTorch can index and batch.

    Item i is a dict in the format agreed on slide 2:
      x            float32 tensor [1, 256]  rescaled ECG window
      y            int64 tensor   []        0 = normal, 1 = abnormal
      beat_id      str                      e.g. "214:259125"
      record_id    str                      e.g. "214"
      sample_index int64 tensor   []        position of the beat in the recording

    PyTorch's DataLoader stacks 64 items into a batch, so models receive
    x as [64, 1, 256] and y as [64]. The "1" is the single ECG lead (channel).
    """

    def __init__(self, windows: np.ndarray, rows: list[dict], mean: float, std: float):
        # Rescale once here, so every batch is ready to use straight away.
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
    """THE MAIN FUNCTION: return (train_loader, val_loader, test_loader).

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
    """Training-split counts as [normal_count, abnormal_count].

    Role 4's fit() uses these to weight the loss, so the rarer abnormal beats
    count as much in total as the normal ones.
    """
    cfg = _cfg(config)
    out = prepare_data(cfg)
    return json.loads((out / "class_counts.json").read_text())["train"]


def summary(config: dict | None = None) -> str:
    """A short text table of beats per split, for quick sanity checks."""
    cfg = _cfg(config)
    out = prepare_data(cfg)
    counts = json.loads((out / "class_counts.json").read_text())
    norm = json.loads((out / "normalization.json").read_text())
    lines = [f"MIT-BIH {PROTOCOL_VERSION} ({cfg['mode']} mode) -> {out}",
             f"{'split':<6} {'normal':>8} {'abnormal':>9} {'total':>8} {'% abnormal':>11}"]
    for split in ("train", "val", "test"):
        if split in counts:
            n, a = counts[split]
            lines.append(f"{split:<6} {n:>8} {a:>9} {n + a:>8} {100 * a / (n + a):>10.1f}%")
    lines.append(f"normalization: mean={norm['mean']:.6f} mV, std={norm['std']:.6f} mV")
    return "\n".join(lines)


# ===========================================================================
# 5. Command line
# ===========================================================================

def _main() -> None:
    parser = argparse.ArgumentParser(description="Role 1 data pipeline (MIT-BIH, v1).")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--mode", default="full", choices=["full", "sample"])
    parser.add_argument("--download", action="store_true", help="download MIT-BIH from PhysioNet")
    parser.add_argument("--prepare", action="store_true", help="(re)build the processed files")
    parser.add_argument("--check", action="store_true", help="print a summary and one batch")
    args = parser.parse_args()
    cfg = _cfg({"data_dir": args.data_dir, "mode": args.mode})

    if args.download:
        print("MIT-BIH saved in", download_mitdb(cfg["data_dir"]))
    if args.prepare:
        prepare_data(cfg, force=True)
    if args.prepare or args.check:
        print(summary(cfg))
    if args.check:
        train, _, _ = get_loaders(cfg)
        batch = next(iter(train))
        print("x:", tuple(batch["x"].shape), batch["x"].dtype,
              "| y:", tuple(batch["y"].shape), batch["y"].dtype,
              "| sample_index:", tuple(batch["sample_index"].shape))
        print("first beat_ids:", batch["beat_id"][:3], "| record_ids:", batch["record_id"][:3])
        print("class_counts for fit():", get_class_counts(cfg))


if __name__ == "__main__":
    _main()
