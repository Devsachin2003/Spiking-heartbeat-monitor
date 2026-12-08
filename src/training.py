"""Train the original models and fixed-budget development candidates."""

import random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .artifacts import save_checkpoint, save_json
from .efficiency import profile_inference, report_activity
from .evaluation import breakdown, evaluate, metrics, prediction_table, tensor_inputs
from .models import build_model, count_trainable_parameters, describe_model, forward_logits
from .models.options import uses_rhythm
from .models.snn_common import DevelopmentSNN, spike_rate_penalty
from .settings import StudySettings


def seed_everything(
    seed: int = 42, deterministic: bool = True
) -> None:
    """Seed Python, NumPy (if installed) and PyTorch random number generators.

    Args:
        seed: Seed applied to every generator.
        deterministic: If true, disable cuDNN autotuning and request
            deterministic cuDNN kernels. This improves run-to-run repeatability
            on one machine but does not guarantee bitwise identity across
            devices or PyTorch versions.
    """
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def train(output, args, variant, rows, x, labels, is_val, rhythm, metadata, study=StudySettings()):
    """Fit on development training indices and score a held-out fold when supplied."""
    begin = perf_counter()
    deadline = begin + 29 * 60
    seed_everything(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    options = study.model
    model = build_model(variant, options).cuda()
    inputs = tensor_inputs(x, variant, options)
    train_ids = torch.from_numpy(np.flatnonzero(~is_val))
    val_ids = torch.from_numpy(np.flatnonzero(is_val)).cuda()
    fit_only = getattr(args, "fit_only", False)
    if fit_only != (len(val_ids) == 0) or (fit_only and (not args.protocol or args.smoke)):
        raise ValueError("A fit-only run requires the full development cohort and a fixed training budget.")
    if args.smoke:
        train_ids = train_ids[torch.randperm(len(train_ids), generator=generator)[:2 * args.batch_size]]
        val_ids = val_ids[torch.randperm(len(val_ids), generator=generator)[:2 * args.batch_size].cuda()]
    counts = torch.bincount(labels[train_ids.cuda()], minlength=2)
    if (counts == 0).any():
        raise ValueError("Training requires both labels.")
    # Inverse-frequency weights give each class equal total weight in the training subset.
    weights = counts.sum() / (2 * counts)
    if study.weighting == "sqrt":
        weights = weights.sqrt()
    if study.weighting == "none":
        weights = torch.ones_like(weights)
    rr = rhythm if uses_rhythm(variant, options) else None
    count = count_trainable_parameters(model)
    settings = {
        **metadata, "variant": variant, "parameter_count": count, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "smoke": args.smoke, "optimizer": study.optimizer, "class_weights": weights.tolist(),
        "training_counts": counts.tolist(), "weight_decay": study.weight_decay,
        "weighting": study.weighting, "schedule": study.schedule, "profile": study.profile,
        "activity_weight": study.activity_weight,
        "selection": "fixed final epoch" if args.protocol else "highest development BA, earliest on ties",
        "architecture": describe_model(variant, model, options),
    }
    save_json(output / "config.json", settings)
    optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[study.optimizer]
    optimizer = optimizer_class(model.parameters(), lr=args.lr, weight_decay=study.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if study.schedule == "cosine" else None)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    history, best = [], -1.0
    checkpoint = output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        t = perf_counter()
        model.train()
        order = train_ids[torch.randperm(len(train_ids), generator=generator)].cuda()
        total_loss = total_weight = 0.
        penalty_total = 0.
        gradient = {}
        for step, idx in enumerate(order.split(args.batch_size)):
            if perf_counter() >= deadline:
                raise TimeoutError("Run reached the 29-minute training time limit.")
            target = labels[idx]
            optimizer.zero_grad(set_to_none=True)
            batch_rr = rr[idx] if rr is not None else None
            if study.activity_weight:
                logits, first, second = model(inputs[idx], batch_rr, traces=True)
                penalty = study.activity_weight * spike_rate_penalty(first, second)
            else:
                logits = forward_logits(model, inputs[idx], batch_rr)
                penalty = 0.
            loss_sum = criterion(logits, target)
            # Retain the weight sum so epoch loss accounts for differing batch composition.
            batch_weight = weights[target].sum()
            loss = loss_sum / batch_weight + penalty
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            if step == 0:
                gradient = {name: p.grad.norm().item() for name, p in model.named_parameters()}
                if not np.isfinite(list(gradient.values())).all():
                    raise ValueError("Nonfinite gradient.")
            optimizer.step()
            if isinstance(model, DevelopmentSNN) and model.bias_cap is not None:
                model.constrain()
            total_loss += loss_sum.item()
            total_weight += batch_weight.item()
            if study.activity_weight:
                penalty_total += penalty.item() * batch_weight.item()
        train_seconds = perf_counter() - t
        row = {"epoch": epoch, "loss": total_loss / total_weight,
               "gradient_norm_first_batch": gradient, "train_seconds": train_seconds,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        if study.activity_weight:
            row["mean_activity_penalty"] = penalty_total / total_weight
        if scheduler is not None:
            scheduler.step()
        message = f"{output.name} epoch {epoch} loss={row['loss']:.5f}"
        if not args.protocol:
            # Preliminary runs used validation selection. Frozen comparisons use the final epoch.
            y, pred, p, _ = evaluate(model, inputs, labels, rr, val_ids, args.batch_size)
            result = metrics(y, pred, p)
            ba = result["balanced_accuracy"]
            if ba is None:
                raise ValueError("Validation requires both classes.")
            if ba > best:
                save_checkpoint(checkpoint, {"model_state": model.state_dict(), "epoch": epoch,
                                             "val_balanced_accuracy": ba})
                best = ba
            row.update(balanced_accuracy=ba, abnormal_recall=result["abnormal_recall"])
            message += f" BA={ba:.4f} abnormal recall={result['abnormal_recall']:.4f}"
        row["epoch_seconds"] = perf_counter() - t
        history.append(row)
        save_json(output / "history.json", history)
        print(f"{message} train={train_seconds:.1f}s total={row['epoch_seconds']:.1f}s", flush=True)
    if args.protocol:
        save_checkpoint(checkpoint, {"model_state": model.state_dict(), "epoch": args.epochs})

    if fit_only:
        return {"checkpoint": checkpoint.name, "epoch": args.epochs,
                "parameters": count, "seconds": perf_counter() - begin}
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state"], strict=True)
    y, pred, p, sums = evaluate(model, inputs, labels, rr, val_ids, args.batch_size, activity=True)
    predictions = prediction_table(rows.iloc[val_ids.cpu().numpy()], y, pred, p)
    predictions.to_csv(output / "predictions.csv", index=False)
    result = {
        **metrics(y, pred, p), "selected_epoch": selected["epoch"], "parameters": count,
        "always_normal": metrics(y, np.zeros_like(pred), np.zeros_like(p)),
        **breakdown(predictions),
        "activity": report_activity(model, variant, x, inputs, labels, val_ids, sums, options),
        "seconds": perf_counter() - begin,
    }
    if not args.protocol and result["balanced_accuracy"] != best:
        raise ValueError("Reloaded checkpoint BA differs from selection.")
    if study.profile:
        profile_ids = val_ids[:128]
        result["gpu_inference"] = profile_inference(
            model, variant, options, x[profile_ids], inputs[profile_ids],
            None if rr is None else rr[profile_ids])
    save_json(output / "metrics.json", result)
    return result
