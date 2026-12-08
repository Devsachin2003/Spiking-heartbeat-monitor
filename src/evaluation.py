"""Compute binary classification metrics and evaluate an encoded cohort."""

import numpy as np
import torch

from .models import forward_logits
from .models.encoding import encode
from .models.options import DEFAULT
from .models.snn_common import DevelopmentSNN
from .data.splitting import patient_groups


def metrics(y, prediction, score):
    """Score class decisions and group tied scores for ROC-AUC and average precision."""
    counts = np.bincount(2 * y + prediction, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = map(int, counts.ravel())
    normal, abnormal = tn + fp, fn + tp
    result = {
        "n": len(y), "confusion": counts.tolist(),
        "normal_recall": tn / normal if normal else None,
        "abnormal_recall": tp / abnormal if abnormal else None,
        "balanced_accuracy": (tn / normal + tp / abnormal) / 2 if normal and abnormal else None,
        "accuracy": (tn + tp) / len(y),
        "abnormal_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
    }
    order = np.argsort(-score, kind="stable")
    # A score cutoff includes the full tie group when computing ranking metrics.
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    positives = np.cumsum(y[order])[ends]
    negatives = ends + 1 - positives
    result["average_precision"] = (
        float((np.diff(positives, prepend=0) * positives / (ends + 1)).sum() / abnormal)
        if abnormal else None
    )
    result["roc_auc"] = (
        float((np.diff(negatives, prepend=0) * (positives + np.r_[0, positives[:-1]])).sum()
              / (2 * normal * abnormal))
        if normal and abnormal else None
    )
    return result


def evaluate(model, inputs, labels, rr, indices, batch_size, activity=False):
    """Return labels, decisions, scores, and optional time-summed spike counts."""
    model.eval()
    pieces = []
    hidden_sum, first_all, second_all = None, [], []
    with torch.no_grad():
        for idx in indices.split(batch_size):
            x, batch_rr = inputs[idx], rr[idx] if rr is not None else None
            if activity and isinstance(model, DevelopmentSNN):
                logits, first, second = model(x, batch_rr, traces=True)
                first_all.append(first.sum(1).cpu())
                second_all.append(second.sum(1).cpu())
            else:
                logits = forward_logits(model, x, batch_rr)
            pieces.append(logits.cpu())
    logits = torch.cat(pieces)
    if not torch.isfinite(logits).all():
        raise ValueError("Evaluation logits are not finite.")
    y = labels[indices].cpu().numpy()
    # The frozen decision uses logits. Class-1 softmax scores support ranking analysis.
    pred, p = logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy()
    if first_all:
        hidden_sum = [torch.cat(rates) for rates in (first_all, second_all)]
    return y, pred, p, hidden_sum


def tensor_inputs(x, variant, options=DEFAULT):
    # Cache deterministic encoding once per fold and cap temporary allocations.
    return torch.cat([encode(chunk, variant, options) for chunk in x.split(4096)])


def prediction_table(rows, y, prediction, score):
    return rows[["beat_id", "record_id", "sample_index", "symbol"]].assign(
        y_true=y, y_pred=prediction, p_abnormal=score)


def breakdown(predictions):
    """Score groups separately, including the correct-class fraction for each subtype."""
    groups = patient_groups()
    patient_ids = predictions.record_id.map(
        lambda record: "+".join(map(str, groups.get(record, (record,)))))
    return {
        "per_record": {str(record): metrics(g.y_true.to_numpy(), g.y_pred.to_numpy(),
                                            g.p_abnormal.to_numpy())
                       for record, g in predictions.groupby("record_id")},
        "per_patient": {patient: metrics(g.y_true.to_numpy(), g.y_pred.to_numpy(), g.p_abnormal.to_numpy())
                        for patient, g in predictions.groupby(patient_ids)},
        "per_subtype": {symbol: {"n": len(g), "recall": float((g.y_true == g.y_pred).mean())}
                        for symbol, g in predictions.groupby("symbol")},
    }
