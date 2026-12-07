"""Run bounded ECG experiments on patient-grouped development folds."""

import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline import count_trainable_parameters, seed_everything
from snn import SpikingHeartbeatClassifier
from train_eval import _save_checkpoint

from .audit import digest, metrics, save_json
from .data import fold_summary, load_development, load_rr, make_folds, prepare_fold, rr_intervals
from .protocol import read_protocol
from .models import (
    DEFAULT, VARIANTS, DevelopmentSNN, build_model, compute_cost, describe_model, encode, encoding_name,
    forward_logits, input_encoder, spike_rate_penalty, time_grid, uses_rhythm,
)
from .settings import StudySettings, read_settings

RUNS = Path("runs/experimental")
LOG = Path("context/EXPERIMENT_LOG.md")


def append_log(lines):
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines) + "\n")


def command():
    return ".venv/Scripts/python.exe -B -u -m experimental.run " + subprocess.list2cmdline(sys.argv[1:])


def evaluate(model, inputs, labels, rr, indices, batch_size, activity=False):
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
        raise ValueError("Validation logits are not finite.")
    y = labels[indices].cpu().numpy()
    pred, p = logits.argmax(1).numpy(), logits.softmax(1)[:, 1].numpy()
    if first_all:
        hidden_sum = [torch.cat(rates) for rates in (first_all, second_all)]
    return y, pred, p, hidden_sum


def report_activity(model, variant, x, inputs, labels, indices, sums, options=DEFAULT):
    if sums is None:
        return {"analytical_cost": compute_cost(variant, 0, 0, 0, options)}
    subset = inputs[indices]
    steps = subset.shape[1]
    signal = time_grid(x[indices], options)[:, 0]
    analog = input_encoder(variant, options) == "current"
    occupancy = subset.ne(0).sum((1, 2)).float().cpu()
    signed = subset[..., 0] - subset[..., 1]
    if not analog:
        # Binary reconstruction uses the first sample and fixed step magnitude.
        signed = signal[:, :1] + options.delta_threshold * signed.cumsum(1)
    y = labels[indices].cpu()
    out = {}
    for name, mask in (("all", torch.ones_like(y, dtype=torch.bool)), ("normal", y == 0), ("abnormal", y == 1)):
        out[name] = {"input_nonzero_steps_per_beat": occupancy[mask].mean().item()}
        for layer, per_beat in enumerate(sums, 1):
            layer_counts = per_beat[mask]
            out[name][f"hidden{layer}"] = {
                "mean_spikes_per_beat": layer_counts.sum(1).mean().item(),
                "silent_neurons": int((layer_counts.sum(0) == 0).sum()),
                "per_neuron_rate": (layer_counts.mean(0) / steps).tolist(),
            }
    with torch.no_grad():
        zero = inputs.new_zeros((1, steps, 2))
        zero_rr = zero.new_zeros((1, 5)) if uses_rhythm(variant, options) else None
        logits, h1, h2 = model(zero, zero_rr, traces=True)
    return {
        "scope": "Fold validation beats; zero probe uses zero standardized morphology and rhythm.",
        "input_type": encoding_name(variant, options),
        "reconstruction_rmse_normalized_units": ((signed - signal) ** 2).mean().sqrt().item(),
        "input_channel_density": occupancy.mean().item() / (2 * steps),
        "input_mean_absolute_current_per_sample": subset.abs().sum(-1).mean().item(),
        "class_activity": out,
        "zero": {"hidden1_spikes": int(h1.sum()), "hidden2_spikes": int(h2.sum()), "logits": logits[0].tolist()},
        "analytical_cost": compute_cost(variant, occupancy.mean().item(),
                                         sums[0].sum(1).mean().item(), sums[1].sum(1).mean().item(), options),
    }


def tensor_inputs(x, variant, options=DEFAULT):
    # Cache deterministic encoding once per fold and cap temporary allocations.
    return torch.cat([encode(chunk, variant, options) for chunk in x.split(4096)])


def benchmark(x, y, batch_size):
    seed_everything(42)
    official = SpikingHeartbeatClassifier().cuda()
    current = DevelopmentSNN("snn").cuda()
    current.load_state_dict(official.state_dict(), strict=True)
    ecg = x[:32]
    encoded = encode(ecg, "snn")
    reference = official.spike_traces(ecg)
    with torch.no_grad():
        logits, first, second = current(encoded, traces=True)
        torch.testing.assert_close(reference["logits"], logits, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(reference["traces"]["hidden1"], first)
        torch.testing.assert_close(reference["traces"]["hidden2"], second)
    labels = y[:len(ecg)]
    nn.functional.cross_entropy(official(ecg)["logits"], labels).backward()
    nn.functional.cross_entropy(current(encoded), labels).backward()
    differences = {}
    for (name, p), q in zip(official.named_parameters(), current.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=5e-4, atol=1e-6)
        differences[name] = (p.grad - q.grad).abs().max().item()
    sampled = torch.randperm(len(y), device=y.device)[:max(1024, batch_size)]
    encoded = encode(x[sampled], "snn")
    results = {}
    for size in sorted({256, 512, 1024, batch_size}):
        opt = torch.optim.Adam(current.parameters(), lr=3e-4)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(5):
            torch.cuda.synchronize()
            t = perf_counter()
            opt.zero_grad(set_to_none=True)
            out = current(encoded[:size])
            nn.functional.cross_entropy(out, y[sampled[:size]]).backward()
            opt.step()
            torch.cuda.synchronize()
            if i:
                times.append(perf_counter() - t)
        results[str(size)] = {
            "train_batch_seconds": times, "median_seconds": float(np.median(times)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
    toy = np.array([0, 360, 540, 900, 1080])
    expected = np.array([[np.nan, np.nan, np.nan], [1, np.nan, np.nan],
                         [0.5, 1, 0.5], [1, .75, 4/3], [.5, 5/6, .6]])
    np.testing.assert_allclose(rr_intervals(toy), expected)
    np.testing.assert_allclose(rr_intervals(toy[:-1]), rr_intervals(toy)[:-1])
    for variant in ("snn_no_bias", "snn_zero_bias"):
        seed_everything(42)
        candidate = DevelopmentSNN(variant).cuda()
        with torch.no_grad():
            _, a, b = candidate(encoded.new_zeros((1, 256, 2)), traces=True)
            assert not (a.any() or b.any())
    return {"parity_batch": len(ecg), "max_gradient_abs_diff": differences, "timings": results,
            "rr_toy_prefix_invariance": True, "zero_input_initialization": True}


@torch.no_grad()
def profile_inference(model, variant, options, raw, inputs, rr):
    """Measure synchronized GPU wall time and incremental allocated memory."""
    model.eval()
    report = {}
    for size in (1, 128):
        x, encoded = raw[:size], inputs[:size]
        rhythms = rr[:size] if rr is not None else None
        for route in ("preencoded", "with_encoder"):
            for _ in range(2):
                data = encoded if route == "preencoded" else encode(x, variant, options)
                forward_logits(model, data, rhythms)
            torch.cuda.synchronize()
            del data
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(8):
                torch.cuda.synchronize()
                started = perf_counter()
                data = encoded if route == "preencoded" else encode(x, variant, options)
                forward_logits(model, data, rhythms)
                torch.cuda.synchronize()
                times.append((perf_counter() - started) * 1000)
                del data
            report[f"{route}_batch_{size}"] = {
                "median_ms_per_batch": float(np.median(times)),
                "p90_ms_per_batch": float(np.percentile(times, 90)),
                "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - baseline,
            }
    return report


def train(output, args, variant, rows, x, labels, is_val, rhythm, metadata, study=StudySettings()):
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
            y, pred, p, _ = evaluate(model, inputs, labels, rr, val_ids, args.batch_size)
            result = metrics(y, pred, p)
            ba = result["balanced_accuracy"]
            if ba is None:
                raise ValueError("Validation requires both classes.")
            if ba > best:
                _save_checkpoint(checkpoint, {"model_state": model.state_dict(), "epoch": epoch,
                                             "val_balanced_accuracy": ba})
                best = ba
            row.update(balanced_accuracy=ba, abnormal_recall=result["abnormal_recall"])
            message += f" BA={ba:.4f} abnormal recall={result['abnormal_recall']:.4f}"
        row["epoch_seconds"] = perf_counter() - t
        history.append(row)
        save_json(output / "history.json", history)
        print(f"{message} train={train_seconds:.1f}s total={row['epoch_seconds']:.1f}s", flush=True)
    if args.protocol:
        _save_checkpoint(checkpoint, {"model_state": model.state_dict(), "epoch": args.epochs})

    if fit_only:
        return {"checkpoint": checkpoint.name, "epoch": args.epochs,
                "parameters": count, "seconds": perf_counter() - begin}
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state"], strict=True)
    y, pred, p, sums = evaluate(model, inputs, labels, rr, val_ids, args.batch_size, activity=True)
    predictions = rows.iloc[val_ids.cpu().numpy()][["beat_id", "record_id", "symbol"]].assign(
        y_true=y, y_pred=pred, p_abnormal=p)
    predictions.to_csv(output / "predictions.csv", index=False)
    result = {
        **metrics(y, pred, p), "selected_epoch": selected["epoch"], "parameters": count,
        "always_normal": metrics(y, np.zeros_like(pred), np.zeros_like(p)),
        "per_record": {str(record): metrics(g.y_true.to_numpy(), g.y_pred.to_numpy(), g.p_abnormal.to_numpy())
                       for record, g in predictions.groupby("record_id")},
        "per_subtype": {symbol: {"n": len(g), "recall": float((g.y_true == g.y_pred).mean())}
                        for symbol, g in predictions.groupby("symbol")},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--models", nargs="+", choices=VARIANTS, default=["ann", "snn"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--protocol", type=Path, help="Frozen development protocol for fixed-epoch runs.")
    parser.add_argument("--study", action="store_true", help="Run an ablation on frozen patient folds.")
    parser.add_argument("--settings", type=Path, help="Per-model options for a frozen-fold study.")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("run_id must use letters, digits, hyphens or underscores.")
    if not 1 <= args.epochs <= 30 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Supply 1–30 epochs, a positive batch size and a positive learning rate.")
    if len(args.models) != len(set(args.models)):
        parser.error("Specify each variant once.")
    if args.settings and not args.study:
        parser.error("--settings requires --study.")
    if args.study and args.protocol is None:
        parser.error("--study requires the frozen --protocol.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(1)
    root = RUNS / args.run_id
    root.mkdir(parents=True)
    started = perf_counter()
    append_log([f"## {datetime.now().date()} {args.run_id}",
                f"- Started `{command()}`. Output: `{root.as_posix()}`."])
    try:
        rows, windows = load_development(args.data_dir)
        frozen = read_protocol(args.protocol, rows, args.data_dir) if args.protocol else None
        if frozen is not None:
            fixed = frozen["training"]
            if not args.study and (args.epochs != fixed["epochs"] or args.batch_size != fixed["batch_size"]
                    or args.lr != fixed["lr"] or args.seed not in fixed["seeds"]
                    or set(args.models) != set(fixed["models"]) or args.smoke or args.benchmark):
                raise ValueError("Specify the complete model set and exact training budgets from the frozen protocol.")
            folds = frozen["validation_records"]
            composition = {"folds": frozen["folds"], "locked_test_records": frozen["locked_test_records"]}
        else:
            folds = make_folds(rows)
            composition = fold_summary(rows, folds)
        settings = read_settings(args.settings, args.models)
        rr = load_rr(rows, args.data_dir) if any(uses_rhythm(s, settings[s].model) for s in args.models) else None
        prepared = {}
        for preprocessing in sorted({cfg.preprocessing for cfg in settings.values()}):
            x, labels, is_val, rhythm, norm = prepare_fold(rows, windows, folds[args.fold], rr, preprocessing)
            prepared[preprocessing] = (x.cuda(), labels.cuda(), is_val,
                                       rhythm.cuda() if rhythm is not None else None, norm)
        del windows
        paths = list(Path("experimental").glob("*.py")) + [
            Path(n) for n in ("snn.py", "baseline.py", "data.py", "train_eval.py")]
        data_path = args.data_dir / "processed/v1_full"
        paths += [data_path / n for n in ("manifest.csv", "windows.npz")]
        if args.settings is not None:
            paths.append(args.settings)
        if rr is not None:
            paths += [args.data_dir / "mitdb" / f"{record}.atr" for record in sorted(set(rows.record_id))]
        metadata = {
            "command": command(), "normalization": {name: data[4] for name, data in prepared.items()},
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "sha256": {path.as_posix(): digest(path) for path in sorted(paths)},
            "environment": {name: importlib.metadata.version(name) for name in ("torch", "snntorch", "numpy", "pandas", "wfdb")},
            "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "fold": args.fold, "split": composition["folds"][args.fold], "study": args.study,
            "protocol": {"path": args.protocol.as_posix(), "sha256": digest(args.protocol)} if frozen else None,
        }
        save_json(root / "folds.json", composition)
        save_json(root / "setup.json", metadata)
        append_log([f"- Fold {args.fold}, seed {args.seed}. Counts, subtype coverage, training-only normalization,"
                    f" source/data hashes and record IDs are in `{root.as_posix()}/setup.json` and `folds.json`."])
        if args.benchmark:
            x, labels, _, _, _ = prepared["global"]
            report = benchmark(x, labels, args.batch_size)
            save_json(root / "benchmark.json", report)
            print(json.dumps(report, indent=2), flush=True)
            append_log([f"- GPU benchmark and official-model parity checks completed. See `{root.as_posix()}/benchmark.json`."])
        else:
            for variant in args.models:
                output = root / variant
                output.mkdir()
                study = settings[variant]
                x, labels, is_val, rhythm, norm = prepared[study.preprocessing]
                result = train(output, args, variant, rows, x, labels, is_val, rhythm,
                               {**metadata, "normalization": norm}, study)
                activity = result["activity"].get("zero")
                prefix = "Smoke" if args.smoke else "Development"
                append_log([
                    f"- {prefix} {variant}: epoch {result['selected_epoch']}, "
                    f"BA {result['balanced_accuracy']:.5f}, normal recall {result['normal_recall']:.5f}, "
                    f"abnormal recall {result['abnormal_recall']:.5f}, ROC-AUC {result['roc_auc']:.5f}, "
                    f"AP {result['average_precision']:.5f}, F1 {result['abnormal_f1']:.5f}, "
                    f"{result['parameters']} parameters, {result['seconds']:.1f} s. "
                    f"A recall {result['per_subtype'].get('A', {}).get('recall', float('nan')):.5f}."
                    + (f" Zero-input hidden spikes {activity['hidden1_spikes']}/{activity['hidden2_spikes']}." if activity else "")
                    + f" See `{output.as_posix()}/metrics.json` for class activity, analytical counts, "
                    "per-record and per-subtype metrics, and `history.json` for runtime, loss and gradients."
                ])
    except Exception:
        trace = traceback.format_exc()
        (root / "failure.txt").write_text(trace, encoding="utf-8")
        append_log([f"- Failed after {perf_counter() - started:.1f} s. See `{root.as_posix()}/failure.txt`.",
                    f"  {trace.strip().splitlines()[-1]}"])
        raise
    append_log([f"- Command completed in {perf_counter() - started:.1f} s."])


if __name__ == "__main__":
    main()
