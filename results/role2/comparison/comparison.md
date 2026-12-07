# Held-out heartbeat comparison

Both validation-selected models were evaluated on the same 20,224 test beats.

| Metric | SNN | Baseline |
|---|---:|---:|
| Balanced accuracy | 45.56% | 55.33% |
| Abnormal recall | 7.13% | 30.07% |
| Abnormal precision | 6.01% | 18.18% |
| Abnormal F1 | 6.52% | 22.66% |
| False positives | 2,833 | 3,433 |
| False negatives | 2,356 | 1,774 |
| Trainable parameters | 8,770 | 8,808 |
| Dense MACs per beat | 2,195,456 | 8,772 |

The SNN averaged 312,063 estimated event-driven synaptic additions per beat. A synaptic addition and a dense MAC represent different execution assumptions. The operation counts do not measure energy or runtime.

The paired errors are tabulated by recording and beat annotation in `errors_by_record_and_annotation.csv`. Beats within a recording are correlated, so the number of beats alone does not establish confidence in a difference between models.
