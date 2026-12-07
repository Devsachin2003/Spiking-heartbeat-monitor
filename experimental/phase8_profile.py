"""Profile Phase 8 checkpoints on identical frozen-fold development windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .audit import save_json
from .data import load_development
from .models import DEFAULT, ModelOptions, build_model, encode, forward_logits
from .phase8 import ROOT, Phase8
from .preprocessing import apply_normalization
from .protocol import PROTOCOL_PATH, read_protocol
from .run import RUNS, evaluate, report_activity


def measure(call, beats, *, cuda=True, warmup=2, repeats=7):
    for _ in range(warmup):
        call()
    if cuda:
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
    median = float(np.median(elapsed))
    result = {
        "median_ms": median, "p90_ms": float(np.percentile(elapsed, 90)),
        "beats_per_second": float(1000 * beats / median),
        "samples_ms": elapsed,
    }
    if cuda:
        peak = torch.cuda.max_memory_allocated()
        result.update(resident_bytes=resident, peak_allocated_bytes=peak,
                      peak_incremental_bytes=peak - resident)
    return result


@torch.no_grad()
def profile(run, variant, windows, labels):
    folder = RUNS / run / variant
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    fields = ModelOptions.__dataclass_fields__
    architecture = {name: val for name, val in config["architecture"].items() if name in fields}
    if "width" in architecture:
        architecture["width"] = tuple(architecture["width"])
    if architecture.get("reset") == "delayed subtract":
        architecture["reset"] = "subtract"
    options = ModelOptions(**architecture) if architecture else DEFAULT
    if options.rhythm:
        raise ValueError("The common profiling cohort covers morphology-only candidates.")
    model = build_model(variant, options).cuda().eval()
    saved = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["model_state"], strict=True)
    norm = config["normalization"]
    measurements = {}
    for size in (1, 128):
        raw = windows[:size]

        def preprocess():
            return torch.from_numpy(apply_normalization(raw, norm)).unsqueeze(1)

        normalized = preprocess().cuda()
        inputs = encode(normalized, variant, options)

        def end_to_end():
            waveform = preprocess().cuda()
            return forward_logits(model, encode(waveform, variant, options)).cpu()

        row = {
            "cpu_preprocessing": measure(preprocess, size, cuda=False),
            "pre_encoded_forward": measure(lambda: forward_logits(model, inputs), size),
            "end_to_end": measure(end_to_end, size),
        }
        if not variant.startswith("ann"):
            row["device_encoding"] = measure(lambda: encode(normalized, variant, options), size)
        measurements[str(size)] = row
        del normalized, inputs
    x = torch.from_numpy(apply_normalization(windows, norm)).unsqueeze(1).cuda()
    events = encode(x, variant, options)
    val_ids = torch.arange(len(x), device="cuda")
    y = torch.tensor(labels, device="cuda", dtype=torch.long)
    _, _, _, sums = evaluate(model, events, y, None, val_ids, 128, activity=True)
    return {"run": run, "variant": variant, "options": architecture, "normalization": norm,
            "parameter_count": sum(p.numel() for p in model.parameters()), "timings": measurements,
            "activity": report_activity(model, variant, x, events, y, val_ids, sums, options)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, windows = load_development(args.data_dir)
    frozen = read_protocol(PROTOCOL_PATH, rows, args.data_dir)
    mask = rows.record_id.isin(frozen["validation_records"][0]).to_numpy()
    y = rows.label.to_numpy()
    rng = np.random.default_rng(821)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(mask & (y == label)), size=64, replace=False)
        for label in (0, 1)
    ])
    rng.shuffle(indices)
    study = Phase8(120)
    state = json.loads((ROOT / "progress.json").read_text(encoding="utf-8"))
    sources = {name: entries[0] for name, entries in study.references.items()}
    for name, cells in state["screen"].items():
        sources[name] = cells[0]
    result = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
              "validation": "frozen fold 0, 64 normal and 64 abnormal, sampling seed 821",
              "beat_ids": rows.iloc[indices].beat_id.tolist(), "profiles": {}}
    for name, shot in sources.items():
        result["profiles"][name] = profile(shot["run"], shot["model"], windows[indices], y[indices])
        print(f"Profiled {name}.", flush=True)
    save_json(ROOT / "profiles.json", result)


if __name__ == "__main__":
    main()

