"""Compare errors on identical ECG beats and retrieve raw waveform windows."""

import numpy as np
import pandas as pd

from .data.mitbih import FS, POST_SAMPLES, PRE_SAMPLES, SPLITS, load_record
from .data.splitting import patient_groups

IDENTIFIERS = ["beat_id", "record_id", "sample_index", "symbol", "y_true"]
OUTCOMES = ["y_pred", "p_abnormal"]


def read_predictions(path, fold=None, seed=None):
    table = pd.read_csv(path)
    for column, value in (("fold", fold), ("seed", seed)):
        if value is not None and column in table:
            table = table.loc[table[column].eq(value)]
    if "sample_index" not in table:
        # Earlier exports store the annotation offset only in the beat ID.
        table = table.assign(sample_index=table.beat_id.str.split(":").str[1].astype(int))
    expected_id = table.record_id.astype(str) + ":" + table.sample_index.astype(str)
    if (table.empty or table.beat_id.duplicated().any() or not table.beat_id.eq(expected_id).all()
            or not table.y_true.isin([0, 1]).all() or not table.y_pred.isin([0, 1]).all()
            or not table.p_abnormal.between(0, 1).all()):
        raise ValueError(f"Expected one valid prediction for each beat in {path}")
    return table[IDENTIFIERS + OUTCOMES].sort_values("beat_id").reset_index(drop=True)


def compare_predictions(paths, fold=None, seed=None):
    """Require the same annotations and labels across models before counting errors."""
    combined = None
    error_columns = []
    label_columns = []
    for name, path in paths.items():
        table = read_predictions(path, fold, seed)
        if combined is None:
            combined = table[IDENTIFIERS].copy()
        if not combined[IDENTIFIERS].equals(table[IDENTIFIERS]):
            raise ValueError(f"Beat identifiers, true labels or annotations differ for {name}.")
        combined[f"{name}_y_pred"] = table.y_pred
        combined[f"{name}_p_abnormal"] = table.p_abnormal
        combined[f"{name}_fp"] = table.y_true.eq(0) & table.y_pred.eq(1)
        combined[f"{name}_fn"] = table.y_true.eq(1) & table.y_pred.eq(0)
        error_columns.extend((f"{name}_fp", f"{name}_fn"))
        label_columns.append(f"{name}_y_pred")
    combined["disagreement"] = combined[label_columns].nunique(axis=1) > 1
    combined["beat_count"] = 1
    groups = patient_groups()
    combined["patient_id"] = combined.record_id.map(
        lambda record: "+".join(map(str, groups.get(record, (record,)))))
    counts = ["beat_count", "disagreement", *error_columns]
    summary = {
        name: combined.groupby(key)[counts].sum().reset_index().to_dict(orient="records")
        for name, key in (("per_record", "record_id"), ("per_patient", "patient_id"),
                          ("per_subtype", "symbol"), ("patient_subtype", ["patient_id", "symbol"]))
    }
    return combined, summary


def waveform(data_dir, record, sample, allow_locked=False):
    """Return the unfiltered MLII waveform around an annotated beat."""
    allowed = set(SPLITS["train"] + SPLITS["val"])
    if allow_locked:
        allowed.update(SPLITS["test"])
    if record not in allowed:
        raise ValueError("Record is outside the authorized waveform cohort.")
    signal, locations, annotations = load_record(record, data_dir / "mitdb")
    start, end = sample - PRE_SAMPLES, sample + POST_SAMPLES
    matched = np.flatnonzero(locations == sample)
    if not len(matched) or start < 0 or end > len(signal):
        raise ValueError("Beat annotation or full raw window is unavailable.")
    return pd.DataFrame({
        "record_id": record, "beat_sample": sample, "sample_index": np.arange(start, end),
        "offset_seconds": np.arange(-PRE_SAMPLES, POST_SAMPLES) / FS,
        "signal_mv": signal[start:end],
    }), [annotations[i] for i in matched]
