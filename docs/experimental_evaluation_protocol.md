# Patient-grouped development evaluation

The development set combines the original training and validation partitions. The ten locked records comprise nine patients because records 201 and 202 belong to one patient. The original split and labels are preserved.

| Original partition | Beats | Normal | Abnormal | Abnormal share | A | L | R | V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 67,047 | 51,961 | 15,086 | 22.50% | 778 | 4,124 | 3,355 | 5,750 |
| Validation | 13,408 | 4,868 | 8,540 | 63.69% | 276 | 3,948 | 3,503 | 675 |
| Locked test | 20,224 | 17,687 | 2,537 | 12.54% | 1,492 | 0 | 397 | 477 |

Original validation contained 7,451 L and R beats, comprising 87.25% of its abnormalities. A beats accounted for 58.81% of locked-test abnormalities. The cohort shift and unequal patient support motivated model-blind development folds. The locked record IDs are 100, 103, 113, 117, 121, 201, 202, 210, 219 and 232.

| Fold | Validation records | Normal | Abnormal |
| --- | --- | ---: | ---: |
| 0 | 101, 111, 116, 122, 124, 203, 208, 209, 215, 221, 231 | 18,908 | 7,872 |
| 1 | 105, 106, 109, 112, 114, 118, 119, 200, 213, 222, 230 | 18,628 | 7,764 |
| 2 | 108, 115, 123, 205, 207, 212, 214, 220, 223, 228, 233, 234 | 19,293 | 7,990 |

Each fold uses the complementary development patients for training. The allocation uses deterministic pair swaps across 48 starts (seed 271828). It prioritizes attainable subtype coverage, then balances normal and abnormal beat counts, the counts of A, F, L, N, R and V, and the number of contributing patients. Model scores play no role. E, S and e each appear in only one development patient. F and j also have strong concentration in a few patients. Subtype recall is descriptive in those cases.

The matched comparison fixes seeds 42 and 43, five epochs, float32, batch size 1,024, Adam at 0.0003, inverse-frequency weights from training labels, and raw-logit argmax. Normalization fits only on the training complement of each fold. The selected model recipes fix the morphology options. The last epoch is scored once per cell. The primary metric is mean fold balanced accuracy, supplemented by subtype recall and within-fold patient bootstrap intervals conditional on the fitted models. The three selected models were fitted on all development patients and evaluated on the reserved cohort. The two original epoch-1 fits were evaluated historically on those same test beats. The report analysis uses the saved predictions for all five fits. [Reproduction commands](reproducibility.md)

The frozen configuration contains the full patient assignments, class and subtype counts and original input hashes. `reproduce --protocol` regenerates the allocation, checks patient separation and confirms the input fingerprints. Development verification also accepts ZIP compression differences when the manifest and canonical train-plus-validation window bytes match their fingerprints. [Frozen protocol](../configs/experimental_development_v1.json)
