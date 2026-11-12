# Role 3 execution plan

## Available now

The baseline code, shared-fit adapter, synthetic tests, demo notebook, methods
write-up, results template and study notes are prepared. The draft PR is for
review of this contribution. Read `baseline_study_notes.md`, then demonstrate
`notebooks/baseline_demo.ipynb`; the notebook uses synthetic inputs explicitly.

## When Role 1 provides code

1. Fetch the shared branch and inspect the actual loader implementation/config.
2. Verify its label mapping, preprocessing, patient split and training-only
   scaler against the team agreement. Obtain retained full-training class counts.
3. Adapt only the Role 3 boundary to the actual config/metadata schema. The
   current adapter's JSON config and extra provenance batch keys are provisional.
4. Run the contract preflight with actual supplied inputs. Resolve discrepancies
   with their owners; do not substitute the independently built local pipeline.
5. Run one real epoch with seed 42 and lr 0.001 in a fresh smoke directory.
6. Inspect `verification.json`, `training.log` and `last.pt`. Confirm finite
   gradients, changed parameters and fresh-model reload agreement.

The smoke check can happen before the final checkpoint-selection decision.
It establishes integration and does not establish final classification quality.

## When Role 4 confirms the final protocol

Use the common shared trainer/evaluator and start a separate final run from
fresh initialization. Do not resume a synthetic/smoke checkpoint as a final run
without an explicit protocol decision. Retain the actual config, data provenance,
training history and checkpoint identity. If fixed epochs are explicitly agreed,
label the checkpoint final-epoch; if validation selection is implemented, record
the selected epoch and criterion. Never use test metrics to select the checkpoint.

Fill `baseline_results_template.md` from the resulting evidence. Obtain the SNN
results from the team before writing comparative claims. Keep abnormal class
mapping, splits and evaluation rules identical across both models.

## Evidence needed for final Role 3 completion

| Deliverable | Current state |
| --- | --- |
| Baseline code, parameters, operation counts | Implemented and software-tested |
| Shared trainer entry point | Prepared; actual loader integration pending |
| Methods, notebook and presentation explanation | Prepared |
| Real-data smoke checkpoint and execution record | Pending Role 1 |
| Final checkpoint and selection record | Pending data + agreed protocol |
| Learning curves and held-out classification metrics | Pending actual experiments |
| Final baseline/SNN comparison | Pending shared evaluation results |

The current shared trainer prints training loss but does not return full history
or implement validation evaluation. Coordinate the missing evaluation/history
interface with Role 4; do not create a second trainer to bypass the decision.
