# Phase 8 computational efficiency optimization

The intermediate grid met the six-cell efficiency trade-off criteria.

The comparisons use the frozen patient-grouped development folds and five fixed epochs, Adam at 0.0003, batch size 1,024 and the existing balanced class weights. The primary reference is the selected full-width causal band-pass four-bin SNN. The previous compact recipe uses 96 and 48 hidden units at 256 steps and a different training recipe. The optimized ANN and accuracy-focused SNN remain separate models.

The shortened SNNs cover the original 256-sample window in 128 or 64 nonoverlapping block means, at 180 or 90 Hz. Each mean is available at the end of its block, preserving the original window completion time. Four bins still span equal portions of that window. The 64-step variant uses a 30 Hz upper band-pass cutoff for additional attenuation before reducing to 90 Hz. These block means and filters are approximate anti-aliasing. Integrating fewer current samples changes the neuron drive. Raising beta to the stride preserves the passive time constant and leaves the models to relearn their synaptic weights. The sparse trial adds 0.2 times the average of the two hidden per-neuron spike rates to cross-entropy.

HW4 cell 38 reports 82.58%, 84.45% and 85.09% as the converted Fashion-MNIST SNN advances from 10 to 30 to 60 steps. This motivates testing diminishing returns. ECG steps correspond to different physical sample intervals in this study. HW4 cell 60 uses a joint CE and reconstruction objective and reports a sparse displayed example. Here, the auxiliary term directly penalizes spike rates across the batch, and activity is measured on an entire validation fold.

## Screening and follow-up

| Candidate | Fold | Seed | BA | Normal recall | Abnormal recall | A recall | Parameters | Steps | Dense MACs | Event additions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| half | 0 | 42 | 75.43% | 68.98% | 81.89% | 6.11% | 9,154 | 128 | 1,081,856 | 135,800 |
| quarter | 0 | 42 | 67.85% | 58.21% | 77.48% | 18.83% | 9,154 | 64 | 541,184 | 52,642 |
| half-mid | 0 | 42 | 75.40% | 67.99% | 82.80% | 5.85% | 7,114 | 128 | 831,936 | 114,083 |
| half-compact | 0 | 42 | 74.60% | 66.79% | 82.41% | 11.70% | 5,330 | 128 | 614,784 | 93,579 |
| half-sparse | 0 | 42 | 75.43% | 71.10% | 79.76% | 5.85% | 9,154 | 128 | 1,081,856 | 111,624 |
| half-fine-delta | 0 | 42 | 71.54% | 64.86% | 78.23% | 7.63% | 9,154 | 128 | 1,081,856 | 140,126 |
| intermediate | 0 | 42 | 79.21% | 74.56% | 83.85% | 3.31% | 7,114 | 192 | 1,247,680 | 184,274 |
| half-mid | 0 | 42 | 75.40% | 67.99% | 82.80% | 5.85% | 7,114 | 128 | 831,936 | 114,083 |
| half-mid | 1 | 42 | 76.56% | 70.51% | 82.60% | 26.68% | 7,114 | 128 | 831,936 | 120,498 |
| half-sparse | 0 | 42 | 75.43% | 71.10% | 79.76% | 5.85% | 9,154 | 128 | 1,081,856 | 111,624 |
| half-sparse | 1 | 42 | 76.53% | 69.84% | 83.22% | 28.57% | 9,154 | 128 | 1,081,856 | 114,578 |
| intermediate | 0 | 42 | 79.21% | 74.56% | 83.85% | 3.31% | 7,114 | 192 | 1,247,680 | 184,274 |
| intermediate | 1 | 42 | 79.97% | 74.14% | 85.81% | 28.84% | 7,114 | 192 | 1,247,680 | 190,312 |
| half-mid | 0 | 42 | 75.40% | 67.99% | 82.80% | 5.85% | 7,114 | 128 | 831,936 | 114,083 |
| half-mid | 1 | 42 | 76.56% | 70.51% | 82.60% | 26.68% | 7,114 | 128 | 831,936 | 120,498 |
| half-mid | 2 | 42 | 79.60% | 89.23% | 69.97% | 39.31% | 7,114 | 128 | 831,936 | 114,534 |
| intermediate | 0 | 42 | 79.21% | 74.56% | 83.85% | 3.31% | 7,114 | 192 | 1,247,680 | 184,274 |
| intermediate | 1 | 42 | 79.97% | 74.14% | 85.81% | 28.84% | 7,114 | 192 | 1,247,680 | 190,312 |
| intermediate | 2 | 42 | 82.09% | 92.61% | 71.56% | 41.03% | 7,114 | 192 | 1,247,680 | 184,870 |
| intermediate | 0 | 43 | 80.14% | 83.69% | 76.59% | 3.05% | 7,114 | 192 | 1,247,680 | 165,009 |
| intermediate | 1 | 43 | 81.85% | 75.07% | 88.64% | 28.84% | 7,114 | 192 | 1,247,680 | 170,827 |
| intermediate | 2 | 43 | 79.69% | 89.28% | 70.10% | 46.21% | 7,114 | 192 | 1,247,680 | 164,905 |

The 128-step shortlist had a large two-fold BA deficit. After this result, the remaining coarse-grid fits were dropped and compute was redirected to the 192-step option. The follow-up retains the same fixed folds and epoch budget. Any completed third-fold output for the coarse shortlist remains in the table.

The adaptive 192-step follow-up linearly samples the normalized, causal band-pass window at uniform centers (270 Hz), with the 112 and 56 hidden units. It uses only samples from the original beat window and adjusts membrane decay by raising the base beta to 256 / 192. Interpolation work is recorded separately.

Screening prioritizes the high-BA region of the Pareto set across BA, dense MACs and event additions, with abnormal recall and class collapse checks. The scalar ranking gives at most 2.5 BA-equivalent points to dense savings, 1.5 to event savings and 2 to A recall. Validation cells already used for screening remain part of the development comparison. Final acceptance requires mean BA within 3 pp of the accuracy SNN and within 1.5 pp of the optimized ANN, abnormal recall within 6 pp and A recall within 8 pp of the accuracy SNN, at least 30% savings on both operation counts, and normal recall of at least 55% on every cell. These are study-specific thresholds.

## Final comparison and inference audit

All rows summarize six matched frozen development cells. BA, normal recall, abnormal recall, A recall and F1 are means over folds and seeds. Original ANN and SNN rows use the original architectures retrained on the same frozen folds. Dense projection MACs and neuron steps are analytical. Event additions count only the two binary-input hidden projections. The common development inference path applies the linear classifier after aggregating each bin. The one-bin original SNN uses H2 × 2 readout MACs and each four-bin candidate uses 4 × H2 × 2, once per beat. The historical submission SNN counted a readout at every step. Rates use the actual number of SNN steps. Zero-input firing is measured with a zero event sequence. No arithmetic-energy coefficients are applied.

| Model | BA | Normal recall | Abnormal recall | A recall | F1 | Parameters | Steps | Neuron updates | Dense MACs | Event adds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ANN | 78.58% | 87.47% | 69.69% | 35.21% | 69.53% | 8,808 | 0 | 0 | 8,772 | — |
| Optimized ANN | 79.70% | 87.36% | 72.04% | 35.26% | 70.91% | 8,808 | 0 | 0 | 8,772 | — |
| Original SNN | 67.24% | 77.61% | 56.88% | 38.85% | 52.87% | 8,770 | 256 | 49,152 | 2,162,816 | 341,840 |
| Accuracy-focused SNN | 81.71% | 84.43% | 79.00% | 24.16% | 73.04% | 9,154 | 256 | 49,152 | 2,163,200 | 354,905 |
| Previous compact SNN | 77.47% | 80.60% | 74.34% | 33.96% | 66.75% | 5,330 | 256 | 36,864 | 1,229,184 | 170,601 |
| Efficiency SNN (intermediate) | 80.49% | 81.56% | 79.43% | 25.21% | 71.19% | 7,114 | 192 | 32,256 | 1,247,680 | 176,699 |

### Matched seed-level scores

| Model | Seed | BA | Normal recall | Abnormal recall | A recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized ANN | 42 | 80.32% | 87.70% | 72.94% | 34.94% |
| Optimized ANN | 43 | 79.09% | 87.03% | 71.15% | 35.58% |
| Accuracy-focused SNN | 42 | 81.90% | 84.01% | 79.79% | 23.94% |
| Accuracy-focused SNN | 43 | 81.53% | 84.86% | 78.20% | 24.37% |
| intermediate | 42 | 80.42% | 80.44% | 80.41% | 24.39% |
| intermediate | 43 | 80.56% | 82.68% | 78.44% | 26.03% |

### Common-cohort activity

A seeded common sample of 64 normal and 64 abnormal fold-0 beats was passed through saved seed-42, fold-0 checkpoints. Event counts and hidden firing rates below use this same sample. The reduction figure also uses this sample, while the final table averages event counts over full validation folds.

| Model | Input events | H1 / H2 mean spikes | H1 / H2 rate (%) | H1 / H2 zero-input spikes |
| --- | ---: | ---: | ---: | ---: |
| Original ANN | — | — | — | — |
| Optimized ANN | — | — | — | — |
| Original SNN | 52.7 | 4598 / 4331 | 14.03 / 26.44 | 4453 / 3656 |
| Accuracy-focused SNN | 59.2 | 4771 / 6028 | 14.56 / 36.79 | 4592 / 5340 |
| Previous compact SNN | 59.2 | 3839 / 1450 | 15.62 / 11.80 | 3771 / 1045 |
| Efficiency SNN (intermediate) | 51.6 | 3201 / 3327 | 14.88 / 30.94 | 2907 / 2449 |

### Inference latency, throughput and allocation

Device: NVIDIA GeForce RTX 5060 Laptop GPU. Synchronized wall times use two warmups and seven repetitions. End-to-end includes CPU filtering and scaling, host-to-device transfer, device encoding, classifier and returning logits to the host. The pre-encoded timing includes only the classifier. Throughput is batch size divided by median batch latency. Memory is incremental peak PyTorch allocation during the batch-128 path. Model state and CUDA context also occupy memory, and allocated bytes exclude the CUDA context and cached unallocated blocks. Throughput reflects this eager dense software path, including its dispatch overhead.

| Model | Preprocess / encode batch-1 ms | Forward batch-1 ms | E2E batch-1 ms | E2E batch-128 ms | E2E beats/s at 128 | Batch-128 peak extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ANN | 0.01 / — | 0.20 | 0.33 | 0.52 | 246675.7 | 0.16 |
| Optimized ANN | 0.02 / — | 0.39 | 0.39 | 0.52 | 244601.6 | 0.16 |
| Original SNN | 0.01 / 52.74 | 339.71 | 368.00 | 381.67 | 335.4 | 32.53 |
| Accuracy-focused SNN | 1.73 / 54.02 | 360.21 | 393.37 | 376.14 | 340.3 | 32.56 |
| Previous compact SNN | 0.77 / 58.75 | 314.73 | 422.60 | 505.77 | 253.1 | 24.52 |
| Efficiency SNN (intermediate) | 0.86 / 43.31 | 244.24 | 318.27 | 306.37 | 417.8 | 21.48 |

![Accuracy, dense work and measured inference latency](../runs/experimental/phase8/accuracy_efficiency.png)

![Computational reductions relative to the accuracy SNN](../runs/experimental/phase8/computational_reductions.png)

### Selection and limitations

On fold 0, the activity penalty changed the 128-step full-width BA by less than 0.01 pp and reduced estimated hidden-projection event additions by 17.8% relative to the unregularized 128-step model. It did not resolve the normal-recall loss on the second fold.

The 64-step grid reached 67.85% BA. Reducing the event threshold on the 128-step grid reached 71.54% BA. These variants did not advance from the first fold.

`intermediate` passed the declared trade-off criteria. Against the accuracy-focused SNN, it changed BA by -1.22 pp, abnormal recall by +0.43 pp and A recall by +1.06 pp. It reduced dense MACs by 42.3% and event-driven hidden additions by 50.2%. Measured batch-1 end-to-end speedup was 1.24×.
The efficiency SNN still took 815.5 times the optimized ANN's batch-1 end-to-end time.

Pooled BA differences use a paired 95% patient bootstrap within folds, conditional on these fitted models and development partitions.

| Seed | Pooled BA delta (pp) | 95% interval (pp) |
| --- | ---: | ---: |
| 42 | -1.45 | -3.92 to +0.82 |
| 43 | -0.96 | -2.43 to +0.37 |

The optimized ANN remains the measured execution baseline. SNN event additions and ANN dense MACs describe different arithmetic. The two SNN hidden layers executed densely on CUDA. These experiments cover already-annotated beat windows and development patients. No electrical energy measurements or locked-test scores are part of Phase 8.

### Reproduction

- `.venv/Scripts/python.exe -B -u -m experimental.phase8` uses the frozen development folds.
- `.venv/Scripts/python.exe -B -u -m experimental.phase8_followup` runs the intermediate-grid fallback when the coarse shortlist misses.
- `.venv/Scripts/python.exe -B -u -m experimental.phase8_profile` writes the common-cohort profiles.
- `.venv/Scripts/python.exe -B -u -m experimental.phase8_finalize` verifies the exports and prepares the final fit.
- Audited 18 Phase 8 exports with 402,425 prediction rows and 177 protected earlier artifacts.
- Full-development epoch-5 checkpoint: `runs/experimental/p8-efficiency-dev-fit/snn_bins/best.pt`. Its recipe and content hashes passed strict reload with a synthetic input.
