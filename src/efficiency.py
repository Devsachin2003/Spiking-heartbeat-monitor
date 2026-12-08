"""Analytical operation counts, spike activity and measured inference timing."""

from time import perf_counter

import numpy as np
import torch

from .data.mitbih import WINDOW
from .data.preprocessing import apply_normalization
from .evaluation import evaluate
from .models import forward_logits
from .models.ann import STATS_PER_BEAT
from .models.encoding import encode, encoding_name, simulation_steps, time_grid
from .models.options import DEFAULT, input_encoder, uses_rhythm


def compute_cost(variant, input_mean, hidden1_mean, hidden2_mean, options=DEFAULT):
    """Count inference operations per beat under dense and idealized event models.

    Event additions assume one addition per outgoing weight of an emitted
    binary spike. GPU latency comes from a separate timing run. Energy was unmeasured.
    """
    rhythm = uses_rhythm(variant, options)
    if variant.startswith("ann"):
        arch = options.ann_architecture
        macs, biases, activations = {
            "mlp": (8772, 36, 34),
            "gelu": (8772, 36, 34),
            "deep": (256 * 32 + 32 * 14 + 14 * 2, 48, 46),
            "temporal": (256 * 24 * 7 + 64 * 36 * 24 * 9 + 288 * 2,
                         256 * 24 + 64 * 36 + 2, 256 * 24 + 64 * 36),
        }[arch]
        return {**dict(STATS_PER_BEAT), "dense_macs": macs + 10 * rhythm,
                "bias_adds": biases, "nonlinear_activations": activations,
                "pool_adds": 64 * 24 * 3 + 8 * 36 * 7 if arch == "temporal" else 0,
                "pool_divisions": 64 * 24 + 8 * 36 if arch == "temporal" else 0,
                "rhythm_logit_adds": 2 * rhythm}
    bins = options.bins or (4 if variant.startswith("snn_bins") else 1)
    h1, h2 = options.width
    analog = input_encoder(variant, options) == "current"
    repeated = variant == "snn_bins_repeated"
    steps = simulation_steps(options)
    # Both hidden layers update every step. The dense readout runs once on the bin rates.
    return {
        "simulation_steps": steps,
        "temporal_reduction_adds": steps if options.time_steps is not None else WINDOW - steps,
        "temporal_reduction_multiplies": 2 * steps if options.time_steps is not None else 0,
        "temporal_reduction_divisions": steps if options.time_stride > 1 else 0,
        "dense_macs": steps * (2 * h1 + h1 * h2) + bins * h2 * 2 + 10 * rhythm,
        "bias_adds": 2 + steps * (0 if variant == "snn_no_bias" else h1 + h2),
        "neuron_updates": steps * (h1 + h2),
        "encoder_steps": steps if analog else steps - 1,
        "rate_adds": (steps - 1 if repeated else steps - bins) * h2,
        "rate_divisions": (bins + repeated) * h2,
        "rate_sorts": h2 if variant == "snn_bins_unordered" else 0,
        "rate_sort_length": bins if variant == "snn_bins_unordered" else 0,
        "rhythm_logit_adds": 2 * rhythm,
        "binary_input_synaptic_acs": None if analog else h1 * input_mean,
        "binary_hidden1_synaptic_acs": h2 * hidden1_mean,
        "hidden2_spikes_per_beat": hidden2_mean,
    }


def report_activity(model, variant, x, inputs, labels, indices, sums, options=DEFAULT):
    """Summarize activity by class and probe firing in the absence of input."""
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
        if not mask.any():
            continue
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
        "scope": "Evaluated beats; zero probe uses zero standardized morphology and rhythm.",
        "input_type": encoding_name(variant, options),
        "reconstruction_rmse_normalized_units": ((signed - signal) ** 2).mean().sqrt().item(),
        "input_channel_density": occupancy.mean().item() / (2 * steps),
        "input_mean_absolute_current_per_sample": subset.abs().sum(-1).mean().item(),
        "class_activity": out,
        "zero": {"hidden1_spikes": int(h1.sum()), "hidden2_spikes": int(h2.sum()), "logits": logits[0].tolist()},
        "analytical_cost": compute_cost(variant, occupancy.mean().item(),
                                         sums[0].sum(1).mean().item(), sums[1].sum(1).mean().item(), options),
    }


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


def measure(call, beats, *, cuda=True, warmup=2, repeats=7):
    """Time warmed calls and record CUDA allocations above the resident baseline."""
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
            # Synchronize so wall time includes completed GPU work.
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
def profile_matched(model, config, options, windows, labels):
    """Profile batches of 1 and 128 from the common development cohort.

    End-to-end timing includes CPU preprocessing, transfers, encoding, and forward.
    Isolated stages show how much work falls outside the classifier.
    """
    variant, norm = config["variant"], config["normalization"]
    measurements = {}
    for size in (1, 128):
        raw = windows[:size]

        def preprocess():
            return torch.from_numpy(apply_normalization(raw, norm)).unsqueeze(1)

        def end_to_end():
            waveform = preprocess().cuda()
            return forward_logits(model, encode(waveform, variant, options)).cpu()

        normalized = preprocess().cuda()
        inputs = encode(normalized, variant, options)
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
    indices = torch.arange(len(x), device="cuda")
    y = torch.tensor(labels, device="cuda", dtype=torch.long)
    _, _, _, wave = evaluate(model, events, y, None, indices, 128, activity=True)
    return {"parameters": config["parameter_count"], "timings": measurements,
            "activity": report_activity(model, variant, x, events, y, indices, wave, options)}
