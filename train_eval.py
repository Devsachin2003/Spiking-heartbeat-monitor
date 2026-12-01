import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from torch import nn


@torch.no_grad()
def _validation_balanced_accuracy(model, val_loader, device):
    model.eval()
    class_totals = torch.zeros(2, dtype=torch.long, device=device)
    correct_totals = torch.zeros_like(class_totals)

    for batch in val_loader:
        inputs = batch["x"].to(device)
        labels = batch["y"].to(device)
        logits = model(inputs, collect_stats=False)["logits"]

        if not torch.isfinite(logits).all():
            raise ValueError("Validation logits are not finite.")

        correct = logits.argmax(dim=1) == labels
        class_totals += torch.bincount(labels, minlength=2)
        correct_totals += torch.bincount(labels[correct], minlength=2)

    if (class_totals == 0).any():
        raise ValueError("The validation loader must contain both classes.")

    return (correct_totals.double() / class_totals).mean().item()


def _save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)

    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def fit(model, train_loader, class_counts, device, *,
        checkpoint_path, epochs=30, lr=0.001, val_loader=None):
    """Train an ECG classifier and save its best validation or final weights."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if val_loader is not None and epochs > 30:
        raise ValueError("Validation runs are limited to 30 epochs.")

    counts = torch.as_tensor(class_counts, dtype=torch.float32, device=device)
    if counts.shape != (2,) or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Supply positive training counts [normal, abnormal].")

    model.to(device)
    weights = counts.sum() / (2 * counts)
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    path = Path(checkpoint_path)
    best_score = float("-inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0

        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad()
            logits = model(x, collect_stats=False)["logits"]
            batch_weight = weights[y].sum()
            loss_sum = loss_fn(logits, y)
            loss = loss_sum / batch_weight
            if not torch.isfinite(loss):
                raise ValueError("Training loss is not finite.")

            loss.backward()
            optimizer.step()

            total_loss += loss_sum.item()
            total_weight += batch_weight.item()

        if total_weight == 0:
            raise ValueError("The training loader is empty.")

        train_loss = total_loss / total_weight
        message = f"Epoch {epoch}/{epochs} | train loss: {train_loss:.4f}"
        if val_loader is None:
            print(message)
            continue

        score = _validation_balanced_accuracy(model, val_loader, device)
        print(f"{message} | val balanced accuracy: {score:.4f}")
        improved = score > best_score

        if improved:
            _save_checkpoint(path, {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_balanced_accuracy": score,
            })
            best_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append((epoch, train_loss, score, improved))
        if epochs_without_improvement == 5:
            print(f"Early stopping at epoch {epoch}.")
            break

    if val_loader is None:
        _save_checkpoint(path, {"model_state": model.state_dict(), "epoch": epochs})
    else:
        with (path.parent / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow((
                "epoch", "train_weighted_loss", "val_balanced_accuracy", "saved_checkpoint"
            ))
            writer.writerows(history)

@torch.no_grad()
def evaluate(model, loader, device, *, checkpoint_path, output_dir,
             split, model_kind):
    """Load a checkpoint and export predictions, metrics, and cost estimates."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val', or 'test'.")
    if model_kind not in ("snn", "baseline"):
        raise ValueError("model_kind must be 'snn' or 'baseline'.")
    if loader is None:
        raise ValueError("Supply an available data loader.")

    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    stat_names = (
        "input_spikes", "hidden1_spikes", "hidden2_spikes",
        "event_synaptic_acs", "dense_macs", "bias_adds",
        "neuron_updates", "encoder_steps",
    )
    cost_totals = dict.fromkeys(stat_names, 0.0)
    confusion = torch.zeros((2, 2), dtype=torch.long)
    seen_ids = set()

    # Publish the complete output folder only after evaluation succeeds.
    with TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder)
        with (staging / "predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow((
                "beat_id", "record_id", "sample_index",
                "y_true", "y_pred", "p_abnormal",
            ))

            for batch in loader:
                x = batch["x"].to(device)
                labels = batch["y"].detach().cpu()
                if labels.dtype != torch.int64 or labels.shape != (x.shape[0],):
                    raise ValueError("Labels must be int64 with shape [B].")
                if not ((labels == 0) | (labels == 1)).all():
                    raise ValueError("Labels must be 0 or 1.")

                output = model(x, collect_stats=True)
                logits = output["logits"]
                if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
                    raise ValueError("Expected finite logits shaped [B, 2].")

                predictions = logits.argmax(dim=1).cpu()
                probabilities = logits.softmax(dim=1)[:, 1].cpu()
                confusion += torch.bincount(
                    2 * labels + predictions, minlength=4
                ).reshape(2, 2)

                for name in stat_names:
                    values = output["stats"][name].detach()
                    if values.shape != labels.shape or not torch.isfinite(values).all():
                        raise ValueError(f"Invalid per-beat cost statistic: {name}")
                    if (values < 0).any():
                        raise ValueError(f"Negative cost statistic: {name}")
                    cost_totals[name] += values.double().sum().item()

                for row in zip(
                    batch["beat_id"],
                    batch["record_id"],
                    batch["sample_index"].tolist(),
                    labels.tolist(),
                    predictions.tolist(),
                    probabilities.tolist(),
                    strict=True,
                ):
                    if row[0] in seen_ids:
                        raise ValueError(f"Duplicate beat ID: {row[0]}")
                    seen_ids.add(row[0])
                    writer.writerow(row)

        count = int(confusion.sum().item())
        if count == 0:
            raise ValueError("The evaluation loader is empty.")

        tn, fp, fn, tp = confusion.flatten().tolist()
        normal_recall = tn / (tn + fp) if tn + fp else None
        abnormal_recall = tp / (tp + fn) if tp + fn else None
        balanced_accuracy = None
        if normal_recall is not None and abnormal_recall is not None:
            balanced_accuracy = (normal_recall + abnormal_recall) / 2

        metrics = {
            "split": split,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_epoch": checkpoint["epoch"],
            "n_beats": count,
            "class_counts": {
                "normal": tn + fp,
                "abnormal": tp + fn,
            },
            "balanced_accuracy": balanced_accuracy,
            "abnormal_recall": abnormal_recall,
            "abnormal_precision": tp / (tp + fp) if tp + fp else 0.0,
            "abnormal_f1": (
                2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            ),
            "accuracy": (tn + tp) / count,
            "confusion_matrix": confusion.tolist(),
            "class_order": [0, 1],
            "confusion_matrix_axes": {
                "rows": "true",
                "columns": "predicted",
            },
            "undefined_precision_f1": 0.0,
            "absent_class_recall_or_balanced_accuracy": None,
        }

        # Additional overhead for the fixed v1 architectures.
        overhead = {"relu_activations": 34}
        if model_kind == "snn":
            overhead = {"readout_adds": 510, "readout_divisions": 2}

        cost = {
            "split": split,
            "model_kind": model_kind,
            "n_beats": count,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "totals": cost_totals,
            "mean_per_beat": {
                name: total / count for name, total in cost_totals.items()
            },
            "additional_overhead_per_beat": overhead,
            "execution_assumptions": {
                "dense_macs": "Dense inference estimate.",
                "event_synaptic_acs": (
                    "Alternative event-based synaptic addition estimate."
                ),
            },
            "scope": (
                "Computational counts; memory traffic and physical energy "
                "are unmeasured."
            ),
        }

        for filename, data in (("metrics.json", metrics), ("cost.json", cost)):
            (staging / filename).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        staging.rename(destination)

    print(f"Evaluated {count} beats ({split}). Saved outputs to {destination}.")
    return metrics