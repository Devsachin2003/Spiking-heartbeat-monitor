# Shared model training

`fit()` trains either the SNN or the baseline, prints the loss after each epoch, and saves the trained weights.

## What each role provides

- **Role 1:** Implement `get_loaders(config)`. For the example below, return the loaders in `(train, val, test)` order. Also share the total counts of normal and abnormal beats in the **training split**, in `[normal_count, abnormal_count]` order.
- **Roles 2 and 3:** Import and instantiate your own model, call Role 1’s function to get the training loader, and pass both to `fit()`. Use your actual module and class names. The model’s `forward()` interface is on slide 2.

## How to use it

In your training script or notebook, import Role 1’s `get_loaders` and use the config agreed with Role 1. Set class_counts to [normal_count, abnormal_count], using the totals Role 1 provides for the training split. Replace `YourModel()` with your model class.

```python
import torch
from train_eval import fit

torch.manual_seed(42)
train_loader, _, _ = get_loaders(config)
model = YourModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fit(
    model,
    train_loader,
    class_counts,
    device,
    checkpoint_path="runs/snn/last.pt",
    epochs=1,
    lr=0.001
)
```

`train_loader` is the local variable holding the training loader returned by `get_loaders(config)`. It hands `fit()` one batch at a time, with ECG windows in `batch["x"]` and labels in `batch["y"]`.

Use `runs/baseline/last.pt` for the baseline. Start with `epochs=1` to check that training works. The optional `epochs` and `lr` arguments default to `30` and `0.001`.