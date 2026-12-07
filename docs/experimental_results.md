# ECG development experiments

## Frozen comparison

All comparisons in this section follow the frozen patient-grouped protocol. Each fold uses the final checkpoint after five epochs, and the fixed patient-level partitions and data transformations are identical for all three variants. Results are from 80,455 development beats per model and seed. The locked test group remains outside the comparison. [Evaluation protocol and fold distributions](experimental_evaluation_protocol.md)

| Seed | Model | Fold 0 BA | Fold 1 BA | Fold 2 BA | Mean BA | Mean normal recall | Mean abnormal recall | Mean ROC-AUC | Mean AP | Mean F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Original ANN | 81.92% | 83.90% | 73.03% | 79.61% | 88.13% | 71.10% | 90.26% | 80.19% | 70.92% |
| 42 | Original SNN | 61.01% | 76.47% | 64.16% | 67.21% | 76.25% | 58.17% | 77.04% | 50.32% | 52.39% |
| 42 | SNN with ordered bins | 74.98% | 83.00% | 79.26% | 79.08% | 79.83% | 78.33% | 87.26% | 78.13% | 69.59% |
| 43 | Original ANN | 79.50% | 80.38% | 72.75% | 77.55% | 86.80% | 68.29% | 89.48% | 78.40% | 68.13% |
| 43 | Original SNN | 58.68% | 73.91% | 69.23% | 67.28% | 78.97% | 55.58% | 77.15% | 50.34% | 53.36% |
| 43 | SNN with ordered bins | 76.45% | 82.75% | 79.42% | 79.54% | 81.81% | 77.27% | 87.62% | 77.76% | 70.10% |

### Paired patient-bootstrap results

Paired intervals concern pooled out-of-fold predictions, whereas the primary values above weight folds equally. The reported 95% percentile intervals use 2,000 resamples of patients within folds, conditional on the trained models. They describe patient-sample variability and exclude uncertainty from retraining on new patients or reference-label errors.

| Seed | Metric | Ordered bins minus original SNN (pp) | 95% interval (pp) |
| --- | --- | ---: | ---: |
| 42 | Balanced accuracy | +11.91 | +1.31 to +21.91 |
| 42 | Abnormal recall | +20.28 | +1.12 to +38.42 |
| 42 | Normal recall | +3.54 | -5.22 to +13.35 |
| 43 | Balanced accuracy | +12.28 | +0.74 to +21.75 |
| 43 | Abnormal recall | +21.67 | -0.90 to +39.90 |
| 43 | Normal recall | +2.89 | -3.86 to +10.35 |

### Pooled abnormal subtype recall

Beat and patient counts use the same frozen fold union for both seeds. Subtype recall is the fraction of each abnormal symbol predicted abnormal. These values are descriptive, especially when patient support is limited.

| Subtype | Beats | Patients | Seed 42 SNN | Seed 42 ordered bins | Seed 43 SNN | Seed 43 ordered bins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,054 | 19 | 40.70% | 20.11% | 39.37% | 22.11% |
| E | 105 | 1 | 0.00% | 27.62% | 0.95% | 24.76% |
| F | 788 | 13 | 92.13% | 72.21% | 91.37% | 75.89% |
| J | 82 | 4 | 12.20% | 29.27% | 14.63% | 23.17% |
| L | 8,072 | 4 | 35.67% | 89.73% | 27.60% | 89.80% |
| R | 6,858 | 5 | 56.31% | 65.11% | 56.85% | 60.38% |
| S | 2 | 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| V | 6,425 | 27 | 89.73% | 92.19% | 90.63% | 92.64% |
| a | 6 | 3 | 100.00% | 83.33% | 100.00% | 83.33% |
| e | 16 | 1 | 0.00% | 18.75% | 0.00% | 25.00% |
| j | 218 | 3 | 4.13% | 1.83% | 2.75% | 0.92% |

### Interpretation

At seed 42, ordered bins improved mean balanced accuracy by +11.87 percentage points and mean abnormal recall by +20.16 points versus the original SNN. Balanced accuracy improved on 3 of 3 folds. Relative to the ANN, ordered bins changed mean balanced accuracy by -0.53 points, normal recall by -8.30 points and abnormal recall by +7.24 points.

At seed 43, ordered bins improved mean balanced accuracy by +12.27 percentage points and mean abnormal recall by +21.69 points versus the original SNN. Balanced accuracy improved on 3 of 3 folds. Relative to the ANN, ordered bins changed mean balanced accuracy by +2.00 points, normal recall by -4.99 points and abnormal recall by +8.98 points.

![Frozen development balanced accuracy](../runs/experimental/frozen-summary/balanced_accuracy.png)

## Preliminary screen

The original screening folds used validation balanced accuracy to select epochs. These comparisons motivated the ordered-bin candidate. They use a different allocation and checkpoint policy from the frozen analysis. Fold-0 results below are screening estimates.

| Variant | Selected epoch | Parameters | BA | Normal recall | Abnormal recall | ROC-AUC | AP | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ANN | 4 | 8,808 | 71.13% | 98.24% | 44.02% | 82.61% | 73.94% | 58.94% |
| ANN + rhythm | 4 | 8,818 | 71.32% | 98.39% | 44.24% | 83.21% | 74.69% | 59.34% |
| Original SNN | 5 | 8,770 | 62.95% | 74.03% | 51.88% | 75.27% | 41.00% | 44.99% |
| SNN without hidden biases | 5 | 8,578 | 58.37% | 17.03% | 99.71% | 80.70% | 48.84% | 44.19% |
| SNN with zero-initialized trainable biases | 4 | 8,770 | 67.55% | 36.61% | 98.49% | 77.74% | 46.14% | 50.41% |
| SNN with signed current | 2 | 8,770 | 60.16% | 79.48% | 40.83% | 57.94% | 38.23% | 40.22% |
| SNN with residual delta | 5 | 8,770 | 66.97% | 77.00% | 56.95% | 78.08% | 46.27% | 50.24% |
| SNN + rhythm | 5 | 8,780 | 68.93% | 73.62% | 64.24% | 78.74% | 47.18% | 52.60% |
| SNN with ordered bins | 5 | 9,154 | 82.62% | 83.39% | 81.85% | 88.76% | 76.34% | 70.49% |

The checkpoint audit reproduced 4,484 and 3,429 hidden spikes on a constant zero-normalized window using the official SNN forward pass. Removing hidden biases eliminated these spikes in screening and lowered normal recall from 74.03% to 17.04%. The zero-initialized trainable-bias model retained lower background firing. Residual delta lowered fixed-step reconstruction error from 0.781 to 0.517 normalized units, increasing sample-step occupancy from 18.84% to 23.97%. Signed current preserved waveform amplitude and underperformed binary delta in that screen.

![Official checkpoint zero-input and real-input activity](../runs/experimental/frozen-summary/checkpoint_activity.png)

## Coursework and compute

The design maps the lecture distinction between timing and rate codes to four ordered 64-step mean-rate bins. The SNN otherwise retains the official beta 0.9, threshold 1, fast-sigmoid slope 25, delayed subtractive reset and two binary polarity channels. HW4's bias-free cells motivated the separate bias ablation. The HW4 hard reset, rectangular surrogate and spiking count readout differ from this model. Core ablations kept the original surrogate and reset fixed. [Lecture notes](../context/LECTURE_KNOWLEDGE.md) [HW4 implementation notes](../context/HW4_IMPLEMENTATION.md)

The ordered readout adds 384 parameters, from 8,770 to 9,154. The accelerated reference applies its affine readout after averaging spikes, an algebraic equivalence checked against the official model on a CUDA batch. The runner's analytical forward counts are 2,162,816 dense MACs for the reference SNN and 2,163,200 for the ordered readout. Both use 49,152 hidden neuron steps per beat. The order-removed readout control was deferred when the protocol was revised. The observed improvement compares the complete readout variants. Operation counts describe mathematical work. Electrical energy was unmeasured.

The ordered-bin model can increase abnormal recall while changing normal recall and rare-subtype behavior. Gold-standard annotations align the fixed morphology windows, which extend 166 samples after the annotated position. The development results do not establish clinical or streaming detection performance. The exploratory screen already used development patients, so frozen reevaluation remains development evidence.

The 18 frozen model-fold evaluations took 23.9 minutes in aggregate, including checkpoint evaluation and metric export. The longest individual fit and evaluation took 143.7 seconds.

## Artifacts

- [Frozen aggregate JSON](../runs/experimental/frozen-summary/summary.json) contains fold means and variability, pooled confusion matrices, subtype results and paired confidence intervals.
- [Experiment log](../context/EXPERIMENT_LOG.md) records commands, seeds, results, run times and interrupted attempts. Each run stores exact record IDs, input and source fingerprints, training-only normalization, checkpoint, metrics and per-beat predictions.
- The project tests and official artifact manifests were verified. Hash-pinned source comment edits are available as a separate patch. [Comment patch](../context/SUBMISSION_COMMENTS.patch)

## Pipeline optimization follow-up

All development comparisons and the input-only fallback are complete. The final recipe is ready.

All follow-up comparisons use the frozen patient folds and fixed final-epoch checkpoints. Screening data also contribute to the six-cell development comparisons. The primary ranking metric is mean fold balanced accuracy. Within the declared near-tie margins, the selection gives priority to atrial premature beat recall and parameter count.

### Current decisions

- SNN reference: `snn_bins` after comparing six matched ordered/unordered cells. Unordered minus ordered mean BA is -0.04 pp.
- ann input: `reference` across screening folds 0 and 1.
- snn_bins input: `bandpass` across screening folds 0 and 1.
- ann architecture: `dropout` in the three-epoch screen.
- snn_bins architecture: `compact` in the three-epoch screen.
- ann training: `reference` in the matched five-epoch screen.
- snn_bins training: `weight-decay` in the matched five-epoch screen.
- ann final: `optimized` by mean six-cell BA, with a 0.5-pp near-tie margin for A recall and parameter count.
- SNN fallback: Compact mean BA was -1.84 pp versus reference. Verify the full-width causal band-pass configuration that improved BA in both input screening folds.
- SNN compact comparison: `incumbent` by mean six-cell BA, with a 0.5-pp near-tie margin for A recall and parameter count.
- SNN final: `filtered` after the fallback comparison and the prespecified 0.5-pp BA margin.

| Readout | Seed | Folds | BA | Normal recall | Abnormal recall | A recall | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| snn | 42 | 3 | 67.21% | 76.25% | 58.17% | 38.90% | 8,770 |
| snn | 43 | 3 | 67.28% | 78.97% | 55.58% | 38.81% | 8,770 |
| snn_bins | 42 | 3 | 79.08% | 79.83% | 78.33% | 21.13% | 9,154 |
| snn_bins | 43 | 3 | 79.54% | 81.81% | 77.27% | 23.53% | 9,154 |
| snn_bins_unordered | 42 | 3 | 78.95% | 81.18% | 76.73% | 24.06% | 9,154 |
| snn_bins_unordered | 43 | 3 | 79.59% | 84.52% | 74.65% | 26.38% | 9,154 |
| snn_bins_repeated | 42 | 3 | 69.67% | 76.48% | 62.87% | 40.85% | 9,154 |

The sorted readout retains four order statistics for each neuron and loses explicit bin positions and cross-neuron bin co-occurrence. The repeated-global control matches the nominal parameter count and has only 64 independent inputs. The repeated readout can alter optimization through its redundant weights. These controls bound the explanation for the gain without equating nominal and effective capacity.

### Screening and confirmation cells

| Run | Model | Fold | Seed | BA | Normal recall | Abnormal recall | A recall | F1 | Parameters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| opt-02-rhythm-s42-f0 | ann | 0 | 42 | 77.61% | 89.76% | 65.47% | 5.34% | 68.89% | 8,818 |
| opt-02-rhythm-s42-f0 | snn_bins | 0 | 42 | 71.18% | 63.29% | 79.08% | 6.87% | 59.18% | 9,164 |
| opt-02-bandpass-s42-f0 | ann | 0 | 42 | 83.48% | 90.23% | 76.73% | 2.54% | 76.65% | 8,808 |
| opt-02-bandpass-s42-f0 | snn_bins | 0 | 42 | 79.96% | 78.62% | 81.30% | 1.53% | 69.89% | 9,154 |
| opt-02-baseline-s42-f0 | ann | 0 | 42 | 79.85% | 89.30% | 70.40% | 2.29% | 71.80% | 8,808 |
| opt-02-baseline-s42-f0 | snn_bins | 0 | 42 | 74.76% | 66.63% | 82.89% | 3.31% | 63.02% | 9,154 |
| opt-02-robust-s42-f0 | ann | 0 | 42 | 82.13% | 90.64% | 73.62% | 1.27% | 75.08% | 8,808 |
| opt-02-robust-s42-f0 | snn_bins | 0 | 42 | 73.10% | 66.03% | 80.17% | 4.83% | 61.25% | 9,154 |
| opt-02-residual-s42-f0 | snn_bins | 0 | 42 | 76.09% | 77.40% | 74.78% | 1.02% | 65.29% | 9,154 |
| opt-02-delta-low-s42-f0 | snn_bins | 0 | 42 | 71.81% | 66.33% | 77.29% | 5.09% | 59.87% | 9,154 |
| opt-02-delta-high-s42-f0 | snn_bins | 0 | 42 | 72.52% | 66.58% | 78.46% | 3.31% | 60.65% | 9,154 |
| opt-02-check-bandpass-ann-s42-f1 | ann | 1 | 42 | 73.09% | 80.52% | 65.66% | 69.27% | 61.83% | 8,808 |
| opt-02-check-robust-ann-s42-f1 | ann | 1 | 42 | 79.62% | 84.34% | 74.90% | 61.99% | 70.50% | 8,808 |
| opt-02-check-bandpass-snn_bins-s42-f1 | snn_bins | 1 | 42 | 84.32% | 80.21% | 88.42% | 28.57% | 74.97% | 9,154 |
| opt-02-check-residual-snn_bins-s42-f1 | snn_bins | 1 | 42 | 83.83% | 75.30% | 92.36% | 32.08% | 73.41% | 9,154 |
| opt-03-reference-s42-f0 | ann | 0 | 42 | 80.99% | 88.25% | 73.72% | 7.89% | 73.01% | 8,808 |
| opt-03-reference-s42-f0 | snn_bins | 0 | 42 | 75.85% | 78.41% | 73.29% | 19.08% | 65.10% | 9,154 |
| opt-03-gelu-s42-f0 | ann | 0 | 42 | 80.17% | 90.10% | 70.25% | 5.60% | 72.41% | 8,808 |
| opt-03-deep-s42-f0 | ann | 0 | 42 | 75.67% | 89.23% | 62.11% | 1.78% | 66.08% | 8,716 |
| opt-03-temporal-s42-f0 | ann | 0 | 42 | 67.57% | 92.73% | 42.42% | 0.25% | 53.06% | 8,582 |
| opt-03-dropout-s42-f0 | ann | 0 | 42 | 81.71% | 87.85% | 75.57% | 7.89% | 73.82% | 8,808 |
| opt-03-zero-bias-s42-f0 | snn_bins | 0 | 42 | 50.65% | 2.69% | 98.62% | 80.92% | 45.62% | 9,154 |
| opt-03-capped-bias-s42-f0 | snn_bins | 0 | 42 | 50.37% | 1.30% | 99.44% | 94.15% | 45.56% | 9,154 |
| opt-03-longer-leak-s42-f0 | snn_bins | 0 | 42 | 75.65% | 79.52% | 71.77% | 16.54% | 64.96% | 9,154 |
| opt-03-higher-threshold-s42-f0 | snn_bins | 0 | 42 | 77.77% | 75.44% | 80.09% | 42.24% | 67.00% | 9,154 |
| opt-03-learn-beta-s42-f0 | snn_bins | 0 | 42 | 76.40% | 79.10% | 73.69% | 12.72% | 65.83% | 9,156 |
| opt-03-hard-reset-s42-f0 | snn_bins | 0 | 42 | 78.06% | 75.17% | 80.95% | 29.77% | 67.29% | 9,154 |
| opt-03-rect-surrogate-s42-f0 | snn_bins | 0 | 42 | 77.35% | 74.51% | 80.18% | 40.97% | 66.43% | 9,154 |
| opt-03-compact-s42-f0 | snn_bins | 0 | 42 | 77.95% | 71.75% | 84.15% | 53.44% | 66.78% | 5,330 |
| opt-03-readout-8-s42-f0 | snn_bins | 0 | 42 | 76.09% | 81.35% | 70.83% | 2.80% | 65.70% | 9,666 |
| opt-04-reference-s42-f0 | ann | 0 | 42 | 83.77% | 90.34% | 77.20% | 2.29% | 77.04% | 8,808 |
| opt-04-reference-s42-f0 | snn_bins | 0 | 42 | 78.32% | 74.37% | 82.28% | 11.45% | 67.48% | 5,330 |
| opt-04-lr-001-s42-f0 | ann | 0 | 42 | 77.78% | 91.84% | 63.72% | 2.54% | 69.52% | 8,808 |
| opt-04-lr-001-s42-f0 | snn_bins | 0 | 42 | 75.48% | 66.52% | 84.44% | 2.04% | 63.76% | 5,330 |
| opt-04-weight-decay-s42-f0 | ann | 0 | 42 | 83.86% | 90.33% | 77.39% | 1.78% | 77.15% | 8,808 |
| opt-04-weight-decay-s42-f0 | snn_bins | 0 | 42 | 78.25% | 72.16% | 84.34% | 34.61% | 67.15% | 5,330 |
| opt-04-sqrt-weights-s42-f0 | ann | 0 | 42 | 77.35% | 91.74% | 62.96% | 1.02% | 68.89% | 8,808 |
| opt-04-sqrt-weights-s42-f0 | snn_bins | 0 | 42 | 70.94% | 87.84% | 54.04% | 1.27% | 58.98% | 5,330 |
| opt-04-cosine-s42-f0 | ann | 0 | 42 | 81.41% | 88.81% | 74.01% | 6.11% | 73.68% | 8,808 |
| opt-04-cosine-s42-f0 | snn_bins | 0 | 42 | 74.97% | 76.58% | 73.36% | 45.80% | 63.90% | 5,330 |
| opt-05-arch-alone-ann-s42-f0 | ann | 0 | 42 | 83.77% | 90.34% | 77.20% | 2.29% | 77.04% | 8,808 |
| opt-05-final-ann-s42-f1 | ann | 1 | 42 | 83.53% | 83.68% | 83.37% | 56.33% | 74.93% | 8,808 |
| opt-05-final-ann-s42-f2 | ann | 2 | 42 | 73.67% | 89.08% | 58.25% | 46.21% | 63.11% | 8,808 |
| opt-05-final-ann-s43-f0 | ann | 0 | 43 | 82.64% | 90.16% | 75.13% | 3.56% | 75.60% | 8,808 |
| opt-05-final-ann-s43-f1 | ann | 1 | 43 | 80.86% | 82.18% | 79.55% | 55.26% | 71.56% | 8,808 |
| opt-05-final-ann-s43-f2 | ann | 2 | 43 | 73.76% | 88.74% | 58.77% | 47.93% | 63.21% | 8,808 |
| opt-05-arch-alone-snn_bins-s42-f0 | snn_bins | 0 | 42 | 74.34% | 65.25% | 83.42% | 9.67% | 62.52% | 5,330 |
| opt-05-final-snn_bins-s42-f1 | snn_bins | 1 | 42 | 80.27% | 73.81% | 86.73% | 31.27% | 69.51% | 5,330 |
| opt-05-final-snn_bins-s42-f2 | snn_bins | 2 | 42 | 70.97% | 94.80% | 47.15% | 27.24% | 59.04% | 5,330 |
| opt-05-final-snn_bins-s43-f0 | snn_bins | 0 | 43 | 77.62% | 77.21% | 78.04% | 41.73% | 67.05% | 5,330 |
| opt-05-final-snn_bins-s43-f1 | snn_bins | 1 | 43 | 81.96% | 74.86% | 89.05% | 31.00% | 71.42% | 5,330 |
| opt-05-final-snn_bins-s43-f2 | snn_bins | 2 | 43 | 75.73% | 90.75% | 60.71% | 37.93% | 66.33% | 5,330 |
| opt-05-filter-only-s42-f2 | snn_bins | 2 | 42 | 81.42% | 93.20% | 69.64% | 41.72% | 74.86% | 9,154 |
| opt-05-filter-only-s43-f0 | snn_bins | 0 | 43 | 80.63% | 84.23% | 77.03% | 1.78% | 71.69% | 9,154 |
| opt-05-filter-only-s43-f1 | snn_bins | 1 | 43 | 83.65% | 78.53% | 88.78% | 28.57% | 73.89% | 9,154 |
| opt-05-filter-only-s43-f2 | snn_bins | 2 | 43 | 80.30% | 91.81% | 68.80% | 42.76% | 72.97% | 9,154 |

### Six-cell combined comparison

| Model | Recipe | Seed | BA | Normal recall | Abnormal recall | A recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ann | reference | 42 | 79.61% | 88.13% | 71.10% | 34.96% | 70.92% |
| ann | reference | 43 | 77.55% | 86.80% | 68.29% | 35.46% | 68.13% |
| ann | candidate | 42 | 80.32% | 87.70% | 72.94% | 34.94% | 71.69% |
| ann | candidate | 43 | 79.09% | 87.03% | 71.15% | 35.58% | 70.12% |
| snn_bins | reference | 42 | 79.08% | 79.83% | 78.33% | 21.13% | 69.59% |
| snn_bins | reference | 43 | 79.54% | 81.81% | 77.27% | 23.53% | 70.10% |
| snn_bins | candidate | 42 | 76.50% | 80.26% | 72.74% | 31.04% | 65.23% |
| snn_bins | candidate | 43 | 78.44% | 80.94% | 75.93% | 36.89% | 68.27% |

### Measured and analytical inference costs

| Reference or selected model | Parameters | Dense MACs | Input event-channel density | Mean spikes H1/H2 | Zero spikes H1/H2 | GPU median batch-1 ms with encoding | GPU batch-128 ms with encoding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original ANN | 8,808 | 8,772 |  |  |  | 0.22 | 0.10 |
| original SNN | 8,770 | 2,162,816 | 10.39% | 4598/4337 | 4453/3656 | 240.95 | 259.57 |
| SNN readout reference | 9,154 | 2,163,200 | 10.39% | 4713/5680 | 4569/5170 | 244.63 | 240.31 |
| selected ann | 8,808 | 8,772 |  |  |  | 0.09 | 0.11 |
| selected snn_bins | 9,154 | 2,163,200 | 11.37% | 4764/6012 | 4592/5340 | 246.89 | 254.60 |
| compact SNN candidate | 5,330 | 1,229,184 | 11.37% | 3837/1443 | 3771/1045 | 201.26 | 243.55 |
| filtered SNN candidate | 9,154 | 2,163,200 | 11.37% | 4764/6012 | 4592/5340 | 246.89 | 254.60 |

Timed passes use synchronized GPU wall time with normalized inputs already resident. They include the SNN software encoder and exclude host transfer, WFDB annotation reading and RR extraction. The profile JSON separates the pre-encoded pass and CPU waveform preprocessing. Memory is incremental peak allocation. Event-driven synaptic operations are analytical and do not measure physical energy.

### Final evaluation preparation

The selected recipe fixes the model configurations, five epochs, seed 42, batch size 1,024, model-specific training settings and logit argmax decision. The final fit procedure refits preprocessing and class weights on all development beats.

```powershell
.venv/Scripts/python.exe -B -u -m experimental.release fit optimized-dev-fit
.venv/Scripts/python.exe -B -u -m experimental.release evaluate-locked optimized-locked-eval --fitted runs/experimental/optimized-dev-fit
```

The second command is reserved for explicit approval. The locked set remains outside this study. [Final candidate recipe](../configs/experimental_optimized_candidates.json)

### Methods and scope

The band-pass option uses a forward Butterworth 0.5 to 40 Hz SOS filter with a first-sample steady-state boundary. Waveform latency stays at the original 166 samples after the annotated beat. Forward filtering changes phase and can introduce window-start transients. The baseline option subtracts the median of the 90 pre-annotation samples. The robust option fits a median and Gaussian-equivalent interquartile scale on training-fold windows. The rhythm branch uses the previous interval and up to five preceding intervals, with training-only scaling and explicit missingness.

The SNN hard-reset case uses snnTorch's delayed zero reset. HW4 uses a differentiable multiplicative reset. The rectangular backward approximant here has half-width 0.2 and height 0.2, with the same strict hard forward threshold. ANN temporal convolutions use two small kernels with average pooling. All architecture screens use three epochs. Input, training and combined comparisons use five epochs. Candidate selection occurred on the development folds. Full metrics and compute estimates accompany each run.

[Experiment log](../context/EXPERIMENT_LOG.md) [Session handoff](../context/SESSION_HANDOFF.md)

### Full-width filtered fallback

The compact recipe had lower mean balanced accuracy than the four-bin reference. The filtered full-width SNN already had two positive matched input comparisons. Its remaining four cells were evaluated with the frozen budget. This fallback was prompted by development results, and its comparison remains exploratory.

| Recipe | Seed | Mean BA | Normal recall | Abnormal recall | A recall | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 42 | 79.08% | 79.83% | 78.33% | 21.13% | 9,154 |
| reference | 43 | 79.54% | 81.81% | 77.27% | 23.53% | 9,154 |
| compact | 42 | 76.50% | 80.26% | 72.74% | 31.04% | 5,330 |
| compact | 43 | 78.44% | 80.94% | 75.93% | 36.89% | 5,330 |
| filtered | 42 | 81.90% | 84.01% | 79.79% | 23.94% | 9,154 |
| filtered | 43 | 81.53% | 84.86% | 78.20% | 24.37% | 9,154 |

Selected SNN recipe: `filtered`.

### Reproducibility verification and uncertainty

Checked patient and beat membership, labels, fixed final epochs, and balanced-accuracy recomputation for 71 experimental model exports. The conditional 95% intervals below bootstrap pooled development predictions by patient within folds.

| Comparison against its matched reference | Seed | Pooled BA difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: |
| ANN dropout | 42 | +0.71 | -0.08 to +1.67 |
| ANN dropout | 43 | +1.55 | +0.28 to +3.14 |
| Compact SNN | 42 | -2.61 | -7.89 to +2.45 |
| Compact SNN | 43 | -1.12 | -5.00 to +2.92 |
| Band-pass SNN | 42 | +2.82 | -0.52 to +6.80 |
| Band-pass SNN | 43 | +1.98 | -0.77 to +4.95 |

![Balanced accuracy and atrial premature beat changes on the frozen development folds](../runs/experimental/optimization-summary/optimization_comparison.png)

### Completed full-development fit

The selected ANN and SNN fit completed at 95.9 minutes into the optimization session. Both used all 80,455 development beats across 34 patients, with training-only statistics and fixed epoch-5 checkpoints. The saved weights were strictly reloaded and passed a synthetic-input forward check. No test data were scored.

The fitted directory is `runs/experimental/optimized-dev-fit`. Its `fit.json` binds both checkpoint hashes to the final configuration. The locked-test command in the results report can use this directory following explicit approval.

## Phase 8 outcome

Efficiency study result: `intermediate`. The optimized ANN and accuracy-focused SNN recipes and checkpoints retain their previous hashes. The locked test remains approval-gated.

Full trade-offs, common-cohort profiles and verification are in `docs/efficiency_optimization.md`. Reproducible outputs are under `runs/experimental/phase8`.

The efficiency SNN uses 192 simulation steps and 7,114 trainable parameters. It reached 80.49% mean development BA versus 81.71% for the accuracy SNN, with 42.3% fewer dense MACs.

The efficiency recipe and verified full-development fit are in `configs/experimental_efficiency_candidate.json` and `runs/experimental/p8-efficiency-dev-fit`.
