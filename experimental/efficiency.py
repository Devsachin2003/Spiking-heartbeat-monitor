"""Measure CUDA inference for a saved development checkpoint."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import apply_rhythm_scaling, load_development, load_rr
from .models import ModelOptions, build_model, uses_rhythm
from .preprocessing import apply_normalization
from .run import RUNS, profile_inference, tensor_inputs


def profile_cell(cell, data_dir=Path("data")):
    folder = RUNS / cell["run"] / cell["model"]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    archive = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    rows, windows = load_development(data_dir)
    selected = np.flatnonzero(rows.record_id.isin(config["split"]["val"]["records"]).to_numpy())[:128]
    data = windows[selected]
    norm = config["normalization"]
    # Keep historical model configurations readable.
    model_fields = ModelOptions.__dataclass_fields__
    options = {k: v for k, v in config["architecture"].items() if k in model_fields}
    if options.get("reset") == "delayed subtract":
        options["reset"] = "subtract"
    if "width" in options:
        options["width"] = tuple(options["width"])
    options = ModelOptions(**options)
    name = cell["model"]
    torch.set_num_threads(1)
    model = build_model(name, options).cuda()
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    x = torch.from_numpy(apply_normalization(data, norm)).unsqueeze(1).cuda()
    rhythm = None
    if uses_rhythm(name, options):
        rr = load_rr(rows, data_dir)[selected]
        rhythm = apply_rhythm_scaling(rr, norm["rr"]["mean"], norm["rr"]["std"]).cuda()
    cost = archive["activity"]["analytical_cost"]
    profile = {"cost": cost, "parameters": archive["parameters"],
               "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "checkpoint": str(folder / "best.pt"),
               "cuda": profile_inference(model, name, options, x,
                                          tensor_inputs(x, name, options), rhythm)}
    for size in (1, 128):
        times = []
        for _ in range(8):
            start = perf_counter()
            apply_normalization(data[:size], norm)
            times.append((perf_counter() - start) * 1000)
        profile[f"cpu_waveform_preprocessing_batch_{size}_median_ms"] = float(np.median(times))
    activity = archive["activity"]
    for k in ("input_channel_density", "zero", "class_activity"):
        if k in activity:
            profile[k] = activity[k]
    return profile

