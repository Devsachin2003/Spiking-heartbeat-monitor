"""One sample-only training pass through Role 4's existing runner."""

import argparse
import json
from pathlib import Path

import torch

from data import get_class_counts, get_loaders
from snn import SpikingHeartbeatClassifier
from train_eval import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/snn_smoke"))
    args = parser.parse_args()
    torch.manual_seed(42)
    # Tiny matrix multiplies run efficiently without a large CPU thread pool.
    torch.set_num_threads(1)
    config = {"mode": "sample", "batch_size": 64, "seed": 42}
    loader, _, _ = get_loaders(config)
    model = SpikingHeartbeatClassifier()
    device = torch.device("cpu")
    checkpoint = args.output_dir / "last.pt"
    fit(model, loader, get_class_counts(config), device,
        checkpoint_path=checkpoint, epochs=1, lr=.001)
    restored = SpikingHeartbeatClassifier()
    restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state"])
    batch = next(iter(loader))
    with torch.no_grad():
        result = model(batch["x"], collect_stats=True)
        torch.testing.assert_close(result["logits"], restored(batch["x"])["logits"])
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    saved.update(loader_config=config, checkpoint_kind="sample-only smoke test")
    torch.save(saved, checkpoint)
    evidence = {
        "purpose": "Sample-only smoke test; not classification results",
        "loader_config": config,
        "torch_version": torch.__version__,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "mean_per_beat_stats": {key: value.float().mean().item() for key, value in result["stats"].items()},
        "checkpoint_reload_passed": True,
    }
    (args.output_dir / "smoke.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
