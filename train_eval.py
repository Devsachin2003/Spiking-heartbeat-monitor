from pathlib import Path

import torch
from torch import nn


def fit(model, train_loader, class_counts, device, *,
        checkpoint_path, epochs=30, lr=0.001):
    """Train one ECG classifier and save its final weights."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    counts = torch.as_tensor(class_counts, dtype=torch.float32, device=device)
    if counts.shape != (2,) or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Supply positive training counts [normal, abnormal].")

    model.to(device)
    weights = counts.sum() / (2 * counts)
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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

        print(f"Epoch {epoch}/{epochs} | train loss: {total_loss / total_weight:.4f}")

    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "epoch": epochs}, path)


