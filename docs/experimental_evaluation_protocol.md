# Patient-grouped ECG evaluation protocol

Frozen on 2026-12-07. The 80,455 development beats come from 34 patients in the original training and validation sets. Patient IDs in this document are the MIT-BIH record identifiers, with same-patient records grouped as in the official protocol.

## Original official partitions

| Official partition | Beat count | Normal | Abnormal | Abnormal share | A | E | F | J | L | N | R | S | V | a | e | j |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 67047 | 51961 | 15086 | 22.50% | 778 | 0 | 772 | 82 | 4124 | 51961 | 3355 | 2 | 5750 | 5 | 0 | 218 |
| val | 13408 | 4868 | 8540 | 63.69% | 276 | 105 | 16 | 0 | 3948 | 4868 | 3503 | 0 | 675 | 1 | 16 | 0 |
| test | 20224 | 17687 | 2537 | 12.54% | 1492 | 1 | 14 | 1 | 0 | 17687 | 397 | 0 | 477 | 144 | 0 | 11 |

The official validation partition contains 7,451 L or R beats, 87.25% of all validation abnormalities. The test partition has no L beats and contains 1,492 A beats, 58.81% of its abnormalities. This is a change in subtype composition as well as prevalence. The locked test record IDs are 100, 103, 113, 117, 121, 201, 202, 210, 219, 232. Records 201 and 202 belong to the same patient, giving nine locked patients. This table uses manifest metadata.

## How the preliminary folds were constructed

The initial allocator grouped records by patient, then evaluated 8,192 deterministic shuffled allocations with NumPy seed 31415 and fold sizes 11, 11 and 12. It penalized missing attainable subtype coverage, normalized subtype-count imbalance and total volume imbalance. Fold order is the lexicographic order of validation record IDs. All completed results from these folds are preliminary screening results. Their checkpoints were selected on the same development folds used for scoring.

## Frozen allocation

The revised allocation uses only the development manifest. It performs deterministic best-improving pair swaps of whole patients from 48 starts, with NumPy seed 271828 and fixed fold sizes 11, 11 and 12. The objective prioritizes attaining all feasible subtype coverage across folds, then balances normal and abnormal beat counts, beat counts in A, F, L, N, R and V, and the number of patients carrying each of those labels. These six subtypes have at least 500 development beats and at least three contributing patients. Ties are resolved by deterministic enumeration. Model metrics and test metadata play no role in the allocator.

The protocol file has SHA-256 `8caff3479a8a76210b9116d16e0dc352ad50e0346e25cec5ebd29dce773a2a20`. The file stores the allocation, expected class and subtype counts, locked records, and input fingerprints. The verification command regenerates the allocation and checks exact file content, group separation and agreement with the local manifest. [Frozen configuration](../configs/experimental_development_v1.json)

## Preliminary allocation patient IDs and counts

| Fold | Partition | Patients | Beats | Normal | Abnormal | % abnormal | Patient IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | train | 23 | 55,062 | 37,733 | 17,329 | 31.47% | 105, 108, 109, 112, 114, 116, 118, 119, 122, 123, 203, 207, 208, 212, 214, 215, 221, 222, 223, 228, 231, 233, 234 |
| 0 | val | 11 | 25,393 | 19,096 | 6,297 | 24.80% | 101, 106, 111, 115, 124, 200, 205, 209, 213, 220, 230 |
| 1 | train | 23 | 52,916 | 38,185 | 14,731 | 27.84% | 101, 106, 108, 109, 111, 114, 115, 116, 119, 122, 124, 200, 205, 209, 212, 213, 220, 221, 223, 228, 230, 231, 233 |
| 1 | val | 11 | 27,539 | 18,644 | 8,895 | 32.30% | 105, 112, 118, 123, 203, 207, 208, 214, 215, 222, 234 |
| 2 | train | 22 | 52,932 | 37,740 | 15,192 | 28.70% | 101, 105, 106, 111, 112, 115, 118, 123, 124, 200, 203, 205, 207, 208, 209, 213, 214, 215, 220, 222, 230, 234 |
| 2 | val | 12 | 27,523 | 19,089 | 8,434 | 30.64% | 108, 109, 114, 116, 119, 122, 212, 221, 223, 228, 231, 233 |

### Preliminary allocation subtype beat counts

| Fold | Partition | A | E | F | J | L | N | R | S | V | a | e | j |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | train | 514 | 105 | 408 | 53 | 5,949 | 37,733 | 5,328 | 2 | 4,738 | 3 | 16 | 213 |
| 0 | val | 540 | 0 | 380 | 29 | 2,123 | 19,096 | 1,530 | 0 | 1,687 | 3 | 0 | 5 |
| 1 | train | 638 | 0 | 413 | 31 | 4,614 | 38,185 | 4,608 | 0 | 4,401 | 4 | 16 | 6 |
| 1 | val | 416 | 105 | 375 | 51 | 3,458 | 18,644 | 2,250 | 2 | 2,024 | 2 | 0 | 212 |
| 2 | train | 956 | 105 | 755 | 80 | 5,581 | 37,740 | 3,780 | 2 | 3,711 | 5 | 0 | 217 |
| 2 | val | 98 | 0 | 33 | 2 | 2,491 | 19,089 | 3,078 | 0 | 2,714 | 1 | 16 | 1 |

### Preliminary allocation contributing validation patients by subtype

| Fold | A | E | F | J | L | N | R | S | V | a | e | j |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7 | 0 | 4 | 1 | 1 | 9 | 1 | 0 | 8 | 1 | 0 | 1 |
| 1 | 5 | 1 | 4 | 2 | 2 | 8 | 2 | 1 | 9 | 1 | 0 | 1 |
| 2 | 7 | 0 | 5 | 1 | 1 | 11 | 2 | 0 | 10 | 1 | 1 | 1 |

## Frozen allocation patient IDs and counts

| Fold | Partition | Patients | Beats | Normal | Abnormal | % abnormal | Patient IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | train | 23 | 53,675 | 37,921 | 15,754 | 29.35% | 105, 106, 108, 109, 112, 114, 115, 118, 119, 123, 200, 205, 207, 212, 213, 214, 220, 222, 223, 228, 230, 233, 234 |
| 0 | val | 11 | 26,780 | 18,908 | 7,872 | 29.40% | 101, 111, 116, 122, 124, 203, 208, 209, 215, 221, 231 |
| 1 | train | 23 | 54,063 | 38,201 | 15,862 | 29.34% | 101, 108, 111, 115, 116, 122, 123, 124, 203, 205, 207, 208, 209, 212, 214, 215, 220, 221, 223, 228, 231, 233, 234 |
| 1 | val | 11 | 26,392 | 18,628 | 7,764 | 29.42% | 105, 106, 109, 112, 114, 118, 119, 200, 213, 222, 230 |
| 2 | train | 22 | 53,172 | 37,536 | 15,636 | 29.41% | 101, 105, 106, 109, 111, 112, 114, 116, 118, 119, 122, 124, 200, 203, 208, 209, 213, 215, 221, 222, 230, 231 |
| 2 | val | 12 | 27,283 | 19,293 | 7,990 | 29.29% | 108, 115, 123, 205, 207, 212, 214, 220, 223, 228, 233, 234 |

### Frozen allocation subtype beat counts

| Fold | Partition | A | E | F | J | L | N | R | S | V | a | e | j |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | train | 661 | 105 | 409 | 53 | 5,949 | 37,921 | 4,075 | 0 | 4,269 | 4 | 16 | 213 |
| 0 | val | 393 | 0 | 379 | 29 | 2,123 | 18,908 | 2,783 | 2 | 2,156 | 2 | 0 | 5 |
| 1 | train | 683 | 105 | 418 | 79 | 5,581 | 38,201 | 4,693 | 2 | 4,276 | 3 | 16 | 6 |
| 1 | val | 371 | 0 | 370 | 3 | 2,491 | 18,628 | 2,165 | 0 | 2,149 | 3 | 0 | 212 |
| 2 | train | 764 | 0 | 749 | 32 | 4,614 | 37,536 | 4,948 | 2 | 4,305 | 5 | 0 | 217 |
| 2 | val | 290 | 105 | 39 | 50 | 3,458 | 19,293 | 1,910 | 0 | 2,120 | 1 | 16 | 1 |

### Frozen allocation contributing validation patients by subtype

| Fold | A | E | F | J | L | N | R | S | V | a | e | j |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6 | 0 | 4 | 1 | 1 | 9 | 2 | 1 | 9 | 1 | 0 | 1 |
| 1 | 6 | 0 | 4 | 2 | 1 | 9 | 1 | 0 | 9 | 1 | 0 | 1 |
| 2 | 7 | 1 | 5 | 1 | 2 | 10 | 2 | 0 | 9 | 1 | 1 | 1 |

## Separation and representativeness

Both allocations pass patient-group, record and beat separation checks. Every development patient appears in exactly one validation fold and in the training complement of the other two. The patient-group intersection between each training and validation partition is empty. The intersection between development patients and all nine locked test patients is empty. The training runner opens only the original train and validation arrays. Grouping is based on the patient linkage available in the official MIT-BIH protocol.

Preliminary validation abnormal prevalence ranged from 24.80% to 32.30%, compared with 29.29% to 29.42% in the frozen folds. A beat counts narrow from 98–540 to 290–393. V beat counts narrow from 1,687–2,714 to 2,120–2,156, with nine contributing patients per frozen fold. Both designs cover all feasible fold incidences. Patient-level coverage is stronger evidence than beat totals alone.

E, S and e each occur in only one development patient. When that patient is evaluated, the corresponding training fold contains zero beats of that subtype. J occurs in four patients, L in four, R in five, a and j in three each. Two patients account for 734 of the 788 F beats, and patient 222 contributes 212 of the 218 j beats. These concentrations remain even after balancing. The folds support a binary development comparison and descriptive estimates for common subtype recall. They give limited evidence for subtype-specific generalization in L, R, J, a and j and no across-patient subtype estimate for E, S or e.

## Matched evaluation and interpretation

The frozen comparison includes the original ANN, the original SNN and the screened ordered four-bin SNN. All start from scratch on identical train/validation membership, seeds 42 and 43, float32, batch size 1,024, five epochs, Adam at 0.0003 and zero weight decay. They share training-only global scaling, inverse-frequency training weights, seed-specific minibatch order, and argmax decisions. The final epoch is fixed before training. It is evaluated once on the full outer development fold. No training decision depends on its validation scores. Unsuccessful screening candidates are omitted from the frozen comparison.

Primary scores are the mean of fold balanced accuracies, reported separately for each seed. Report per-fold recall, pooled predictions, record and subtype metrics, and paired patient bootstrap intervals conditional on trained models. Subtype reports give beat and patient support, including zero-support folds. Each seed uses the same patients, and cross-validation training sets overlap. Model selection in preliminary screening already used some of these patients, so the frozen comparison remains developmental. Independent confirmation needs fresh patients. Any locked-test evaluation requires a separate discussion first.

## Reproducibility

```powershell
.venv/Scripts/python.exe -B -m experimental.protocol
.venv/Scripts/python.exe -B -u -m experimental.run frozen-replay --protocol configs/experimental_development_v1.json --fold 0 --seed 42 --epochs 5 --batch-size 1024 --lr 0.0003 --models ann snn snn_bins
```

Each run writes exact command, file hashes, fold assignments, normalization, training history, checkpoint, metrics and predictions under `runs/experimental`. [Experiment log](../context/EXPERIMENT_LOG.md)
