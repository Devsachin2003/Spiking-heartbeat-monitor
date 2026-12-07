# Reproducibility and evidence

## Evaluation scope

The primary comparison uses the three frozen validation folds and seeds 42 and 43. Each fold checkpoint is scored on its patient-disjoint validation partition. The three full-development checkpoints in `results/models/` use all 34 development patients and are reserved for the future locked evaluation. The earlier official results in `results/role2/` and `results/role3/` are historical. Their held-out scores were already inspected during the original project and were excluded from candidate selection in these experiments. See [original generalization results](baseline_results.md) and [official and frozen subtype distributions](experimental_evaluation_protocol.md).

## Evidence index

| Path | Contents |
| --- | --- |
| `configs/experimental_development_v1.json` | Input hashes, patient IDs, label and subtype counts, training and scoring protocol |
| `results/models/manifest.json` | Full-fit recipe, fingerprints, normalization, original fit metadata and exact checkpoint SHA-256 |
| `results/study/comparison.json` | Six model comparisons, six fold–seed metrics per model and hashes for the retained checkpoints |
| `results/study/trials.json.gz` | 118 completed development cells with scope, training configs, scaling, confusion matrices, classification metrics, per-record and subtype results, activity and source hashes |
| `results/study/predictions/*.csv.gz` | Paired beat predictions for original controls, the three selected models and the earlier compact SNN |
| `results/study/analyses/` | Frozen control summaries, intervals, rhythm/subtype diagnostics, measured GPU profiles and protected artifact fingerprints |
| `results/study/source-index.json` | Original archive paths for copied analyses and figures |
| `results/study/publication_verification.json` | Checkpoint hashes, CPU/CUDA output parity, split regeneration, full-fold replay and archive verification |

The prediction tables store the originating run, seed, fold, beat ID, MIT-BIH record, original sample index, annotation subtype, binary target, binary prediction and abnormal-class probability. A beat may occur for both seeds. Align using seed, fold and beat ID. `errors` verifies all identifiers and labels before counting disagreements, false positives and false negatives by patient, record and subtype. `waveform` retrieves the unaltered MLII segment from the original recording.

Analytical operation estimates, estimated event-driven additions and spike counts are nested under `activity`. Measured wall time, throughput and peak allocated bytes are under `timings` in `analyses/profiles.json`. The common profile uses a fixed sample of 128 validation beats from fold 0. Patient bootstrap intervals are conditional on the saved development predictions and fixed splits. See [efficiency methods and findings](efficiency_optimization.md).

## Replay

```bash
python -m src.cli reproduce
python -m src.cli reproduce --protocol
python -m src.cli train --trial opt-02-bandpass-s42-f0/snn_bins --fold 0 --seed 42 --output runs/replay-bandpass
python -m src.cli evaluate --fold 0 --seed 42 --models original_ann original_snn optimized_ann accuracy_snn efficiency_snn --output runs/compare-f0
python -m src.cli errors --evaluation runs/compare-f0 --output runs/errors-f0
```

The named `--trial` is a cell key in `trials.json.gz`. Frozen entries can be replayed by passing their recorded seed and fold. Preliminary screening entries retain their provenance in the catalogue and the original archival runner. For source and artifact recovery, use the experimental branch and the verified workspace archive listed in [the handoff](../context/SESSION_HANDOFF.md). To regenerate the numerical package from extracted originals, use `python -m scripts.consolidate_study <archive-extraction>/runs/experimental --results runs/repack` with a fresh output path.

The original data preparation uses `data.py`. Development loading validates the dataset fingerprints and reads the official training and validation arrays. Waveform retrieval uses the same lead, timing and record reader. Original baselines and handoff checks retain their historical modules and artifact locations for compatibility. Use `src.cli` for the submitted project.

The Phase 9 checks ran on Python 3.12.10, Windows 11, PyTorch 2.11.0+cu128, snnTorch 1.0.0, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1 and WFDB 4.3.1.
The full data prepared from local MIT-BIH files in a fresh directory matched both frozen fingerprints exactly.
