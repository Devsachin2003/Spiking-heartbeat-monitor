# Spiking Heartbeat Monitor

This coursework project compares an artificial neural network (ANN) and two spiking neural networks (SNNs) for patient-independent ECG classification. Each example is a 256-sample MLII window centered on an annotated heartbeat at 360 Hz. The data come from the MIT-BIH Arrhythmia Database on PhysioNet.

## Models and development results

The frozen development protocol uses 80,455 beats from 34 patients across three patient-grouped folds. All models in the table use the same folds and seeds (42 and 43), five epochs, Adam, inverse-frequency training weights, and logit argmax. Scaling statistics come from the training patients in each fold. The optimized ANN uses the original 34-unit MLP with dropout. The accuracy SNN uses a causal bandpass, signed delta events, two leaky integrate-and-fire layers and an ordered four-bin readout. The efficiency SNN uses the same encoding and readout with a 192-step interpolated grid and narrower hidden layers.

| Model | Balanced accuracy | Abnormal recall | Abnormal F1 |
| --- | ---: | ---: | ---: |
| Original ANN | 78.58% | 69.69% | 69.53% |
| **Optimized ANN** | **79.70%** | **72.04%** | **70.91%** |
| Original SNN | 67.24% | 56.88% | 52.87% |
| **Accuracy SNN** | **81.71%** | **79.00%** | **73.04%** |
| **Efficiency SNN** | **80.49%** | **79.43%** | **71.19%** |

Scores are averages across the six fold–seed cells. Final held-out evaluation of the three selected models is pending.

| Model | Parameters | Simulation steps | Dense MACs/beat | Batch-1 end-to-end |
| --- | ---: | ---: | ---: | ---: |
| Optimized ANN | 8,808 | — | 8,772 | 0.39 ms |
| Accuracy SNN | 9,154 | 256 | 2,163,200 | 393.37 ms |
| Efficiency SNN | 7,114 | 192 | 1,247,680 | 318.27 ms |

Dense MACs are analytical. Latencies are medians from the common development profile on an RTX 5060 Laptop GPU. The SNNs execute densely on this GPU, and electrical energy was not measured. Rare subtypes have limited independent patient support. Beat centering relies on reference annotations and assumes a separate beat detector for continuous ECG. See [the split audit](docs/experimental_evaluation_protocol.md) and [the efficiency study](docs/efficiency_optimization.md).

## Run the project

Use Python 3.12 and a PyTorch CUDA build for training and profiling. Verification and inference also support CPU. The verified environment used PyTorch 2.11.0+cu128, snnTorch 1.0.0 and CUDA 12.8. Activate the environment before running the commands below. PowerShell uses `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
# Activate .venv (PowerShell: .venv\Scripts\Activate.ps1, POSIX: source .venv/bin/activate).
python -m pip install -r requirements.txt
python -m src.cli prepare --download
python -m src.cli reproduce --protocol
python -m pytest -q
```

`prepare` reuses existing files. Omit `--download` when `data/mitdb/` already contains the required records. The shared sample is available with `prepare --mode sample`. `reproduce` verifies the saved comparison and checkpoint hashes without training. Add `--protocol` to verify the full data and frozen allocation.

```bash
python -m src.cli evaluate --fold 0 --seed 42 --output runs/eval-f0-s42
python -m src.cli train --model efficiency_snn --fold 0 --seed 42 --output runs/train-f0-s42
python -m src.cli errors --fold 0 --seed 42 --output runs/errors-f0-s42
python -m src.cli profile --output runs/profile.json
```

Repeat the fold commands for folds `0`–`2` and seeds `42`–`43`. Pass `original_ann` and `original_snn` to `evaluate --models` to include the controls. A `train` command without `--fold` refits a selected model on all development patients. The three frozen full-cohort checkpoints are already packaged. Use `python -m src.cli waveform --record 101 --sample 396 --output runs/101-396.csv` to export an original ECG window. Use a fresh output path for each run.

## Repository

- `src/` contains the three principal model implementations and shared data, training, evaluation, efficiency and error-analysis modules.
- `configs/` contains the frozen protocol and fitted recipes. `results/models/` contains the full-development fits and their hashes.
- `results/study/` contains the development evidence, paired predictions and fold checkpoints. `docs/` describes methods and reproducibility. `results/role2/` and `results/role3/` preserve the historical results.

See [the reproducibility and evidence guide](docs/reproducibility.md) for trial replay and data provenance.

## References and acknowledgments

- Moody and Mark, *MIT-BIH Arrhythmia Database*. Data and expert beat annotations supplied by PhysioNet. [Dataset and citation](https://physionet.org/content/mitdb/1.0.0/)
- Eshraghian et al., *Training Spiking Neural Networks Using Lessons From Deep Learning*. [Paper](https://arxiv.org/abs/2109.12894)
- The original course-team data, model and training contributions are preserved in the historical handoffs. OpenAI Codex assisted with experimental implementation, repository integration and verification.
