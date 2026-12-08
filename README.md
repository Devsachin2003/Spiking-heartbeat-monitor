# Spiking Heartbeat Monitor

This Brain-Inspired Computing course project compares conventional and spiking neural networks for patient-independent ECG classification. The models classify 256-sample MLII windows from annotated heartbeats in the MIT-BIH Arrhythmia Database. [Final report](docs/CS525_Final_Report.pdf)

## Results

| Model | Development balanced accuracy | Reserved-test balanced accuracy | Reserved-test abnormal recall |
| --- | ---: | ---: | ---: |
| Original ANN | 78.58% | 55.33% | 30.07% |
| Original SNN | 67.24% | 45.56% | 7.13% |
| Optimized ANN | 79.70% | 71.93% | 63.82% |
| Accuracy SNN | 81.71% | 52.64% | 6.19% |
| Efficiency SNN | 80.49% | 52.96% | 7.41% |

Development averages use three patient-grouped folds and two seeds. The original-model test scores come from historical epoch-1 fits. The three selected models were fitted on all development patients and evaluated on the same 20,224 reserved beats. The efficiency SNN uses a 192-step grid and narrower layers to reduce estimated dense MACs by 42.3% relative to the accuracy SNN. The study measured GPU latency. Electrical energy remains unmeasured. [Study methods](docs/methodology.md) · [Patient split](docs/experimental_evaluation_protocol.md)

## Implementation

| Classifier | Implementation | Trained checkpoint |
| --- | --- | --- |
| Optimized ANN | [ann.py](src/models/ann.py) | [optimized_ann.pt](results/models/optimized_ann.pt) |
| Accuracy-focused SNN | [snn_accuracy.py](src/models/snn_accuracy.py) | [accuracy_snn.pt](results/models/accuracy_snn.pt) |
| Efficiency-focused SNN | [snn_efficiency.py](src/models/snn_efficiency.py) | [efficiency_snn.pt](results/models/efficiency_snn.pt) |

All three classifiers share data preparation, training, and evaluation. The two SNNs also share [LIF dynamics and temporal readout](src/models/snn_common.py) and [delta encoding](src/models/encoding.py).

## Repository structure

```text
configs/                        Patient assignments and model recipes
src/
  data/                         ECG preparation, preprocessing, and patient splits
  models/                       Classifiers and shared model components
  cli.py                        Data, training, evaluation, and verification commands
  training.py, evaluation.py    Shared fitting and scoring
  efficiency.py                 Operation counts and profiling
  statistics.py                 Statistical analysis of saved predictions
  statistical_figures.py        Research figure generation
results/
  models/                       Trained checkpoints and provenance
  study/                        Development fits, trial results, and statistical evidence
docs/                           Report, methodology, and reproducibility guide
tests/                          Model, data, and reproduction checks
```

## Reproduce the report

Use Python 3.12 in an activated virtual environment. The statistics and figures use saved predictions and tracked study evidence. GPU training and profiling use a CUDA build of PyTorch.

```bash
python -m pip install -r requirements.txt
python -m src.cli reproduce
python -m src.statistics --output runs/statistics
python -m src.statistical_figures --data runs/statistics --output runs/statistical-figures
python -m pytest -q
```

The data preparation, checkpoint loading, five-model development replay, training, and profiling commands are in the [reproducibility guide](docs/reproducibility.md).

## References and acknowledgments

- Moody and Mark, *MIT-BIH Arrhythmia Database*. Data and expert beat annotations supplied by PhysioNet. [Dataset and citation](https://physionet.org/content/mitdb/1.0.0/)
- Eshraghian et al., *Training Spiking Neural Networks Using Lessons From Deep Learning*. [Paper](https://arxiv.org/abs/2109.12894)
