import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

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