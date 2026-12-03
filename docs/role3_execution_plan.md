# Role 3 reproduction and team closeout

The baseline experiment is complete. See `docs/baseline_results.md` and
`results/role3/README.md`. Steps 1–6 below describe reproduction in new run folders,
not work still required for the supplied baseline.

The data and shared trainer dependencies are available. Follow the exact commands
in `README_ROLE3.md` from the team repository.

1. Install `requirements.txt`, prepare full data, and run tests.
2. Run `baseline_train.py --check-only`; confirm counts and preprocessing provenance.
3. Run one training-only smoke epoch in a fresh directory. Verify `last.pt` and
   `verification.json`; do not use smoke weights for final evaluation.
4. Run `--protocol validation` from seed-42 initialization in a separate directory.
   Inspect the shared history, learning curves, selected epoch and checkpoint.
5. If justified by validation, record the reason and run the single permitted
   lr=0.0003 trial. Choose the highest validation balanced accuracy; prefer the
   default-lr trial on a tie. Do not tune on held-out results.
6. Coordinate selected baseline/SNN checkpoints with Role 4. Record the selection
   note, then export test predictions, metrics and cost through the shared evaluator.
7. Give predictions to Role 1 and comparison artifacts to Role 4. Complete the
   baseline results template, methods/results explanation and presentation.
8. Push the verified Role 3 update, mark PR #2 ready for review, and merge after review.

The final baseline checkpoint and results are supplied. Remaining team work is
SNN finalization, error analysis, the combined report/presentation and PR review.
