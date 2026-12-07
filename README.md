# Spiking Heartbeat Monitor

This Brain-Inspired Computing course project compares conventional and spiking neural networks for patient-independent ECG classification. The models classify 256-sample MLII windows from annotated heartbeats in the MIT-BIH Arrhythmia Database. [Final report](docs/CS525%20Report.pdf)

## Results

| Model | Development balanced accuracy | Reserved-test balanced accuracy | Reserved-test abnormal recall |
| --- | ---: | ---: | ---: |
| Original ANN | 78.58% | 55.33% | 30.07% |
| Original SNN | 67.24% | 45.56% | 7.13% |
| Optimized ANN | 79.70% | 71.93% | 63.82% |
| Accuracy SNN | 81.71% | 52.64% | 6.19% |
| Efficiency SNN | 80.49% | 52.96% | 7.41% |

Development averages use three patient-grouped folds and two seeds. The original-model test scores come from historical epoch-1 fits. The three selected models were fitted on all development patients and evaluated on the same 20,224 reserved beats. The efficiency SNN uses a 192-step grid and narrower layers to reduce estimated dense MACs by 42.3% relative to the accuracy SNN. The study measured GPU latency. Electrical energy remains unmeasured. [Study methods](docs/methodology.md) · [Patient split](docs/experimental_evaluation_protocol.md)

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
- The course team contributed the original MIT-BIH loader, ANN and SNN models, and shared training and evaluation workflow. OpenAI Codex assisted with experimental implementation, repository integration and verification.
