# Final baseline handoff

Selected model: seed 42, lr=0.0003, epoch 1. `best.pt` is the actual 8,808-parameter
baseline checkpoint (about 40 KB). Full raw ECG windows are not included.

- `experiment.json`: source/environment/data fingerprints and portable loader settings.
- `final_selection.json`, `second_trial_decision.json`, `selection.json`: validation-only decisions before test.
- `trials/`: both training histories, recorded configurations and verification evidence.
- `normalization.json`: use with the checkpoint; do not fit a new normalizer on test data.
- `val/` and `test/`: shared evaluator predictions, metrics and costs.
- `learning_curves.png`, `confusion_matrix.png`: measured selected-run figures.
- `artifact_sha256.json`: hashes of the numerical artifacts and checkpoint.

Paths in packaged configurations and metric metadata were made repository-relative;
CSV line endings were normalized to LF. Numerical values and checkpoint bytes
are unchanged. Historical trial
`config_sha256` values identify the original local configurations, before path
normalization. Use `artifact_sha256.json` to check the portable copies.

## Verify on a fresh clone

```bash
python -m pip install -r requirements.txt
python data.py --download --prepare --check
python scripts/verify_baseline_handoff.py
```

The verifier compares every saved validation/test prediction, ID and label with
this checkpoint, recomputes metrics and costs, and never trains or writes over
results. It was verified on the recorded CPU environment. Different platforms
may differ numerically; the prediction comparison uses explicit tolerances.

To load manually: instantiate `baseline.BaselineMLP()`, load
`torch.load("results/role3/best.pt", map_location="cpu", weights_only=True)["model_state"]`,
call `eval()`, and provide normalized float32 `[B,1,256]` windows from Role 1's loader.
For raw windows use `(x - mean) / std` from `normalization.json` exactly once.

Role 1 can join `test/predictions.csv` to its manifest by `beat_id`. Role 4 can
use `test/metrics.json`, `test/cost.json` and the figures in the combined report.
See [the final baseline results](../../docs/baseline_results.md) for interpretation.
The SNN's final selected result remains a separate team responsibility.

All generated run folders and arbitrary weights remain ignored. This compact,
finalized handoff intentionally tracks one selected checkpoint so teammates can
reproduce the result without depending on a private local run directory.
