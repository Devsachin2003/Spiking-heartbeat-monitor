# Role 3 handoff — workflow update

Role 1's data and Role 4's validation trainer/evaluator are integrated locally.
The baseline architecture and cost contract are unchanged. The entry point now
uses actual loader defaults, performs full-data preflight, supports smoke and
validation-selected training, and delegates evaluation to the shared evaluator.
See `README_ROLE3.md` for the authoritative commands.

## Delivered in this update

- Resolved shared dependency and Git-ignore conflicts, retaining Role 1's sample.
- Automatic training counts and scaler discovery with optional explicit assertions.
- Full-data audit of tensor contracts, patient split, beat IDs and normalization.
- Best-checkpoint verification that reloads selected weights, not final weights.
- Learning curves, saved settings/source/data fingerprints and evaluation exports.
- Regression coverage for earlier best epochs, tie behavior, changed artifacts,
  overwrite refusal and explicit validation-only selection before test exports.

`verification/role3-workflow.json` records executed checks. Historical evidence
under `verification/status.json` describes the original synthetic-only handoff.
It is retained for traceability, not as the current dependency status.

## Remaining responsibilities

Role 3: perform the final validation-selected baseline experiment, select the
allowed learning-rate trial using validation only, and complete the results text.
Role 2: provide its final selected SNN checkpoint and model-specific explanation.
Role 4: coordinate both selections, final test evaluation and comparison figures.
Role 1: use prediction CSVs and the manifest for patient/subtype error analysis.

The baseline adapter can produce validation/test exports through shared
`evaluate()`. Coordinate the final test step; do not repeat test-driven selection.
Supply the chosen run directory (including weights, settings, normalization,
history, verification and exports) separately from Git. No final metrics from
independently authored earlier local experiments are included as team evidence.

This update is prepared locally. GitHub PR #2 must receive the verified changes
and be marked ready for review before it can be merged; local preparation alone
does not update the remote PR.
