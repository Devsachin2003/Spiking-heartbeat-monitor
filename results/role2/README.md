# Final SNN handoff

The selected checkpoint uses seed 42, learning rate 0.0003 and epoch 1.
It achieved 78.80% validation balanced accuracy. The default learning rate
peaked at 66.83%, and its validation score declined while training loss
continued to fall. That pattern prompted the permitted lower-rate trial.
Both trials stopped after six epochs. Selection used validation scores.

On 20,224 held-out beats, the SNN achieved 45.56% balanced accuracy and 7.13%
abnormal recall, compared with 55.33% and 30.07% for the baseline. The SNN
missed 2,356 of 2,537 abnormal beats, including 1,759 of 1,780 in record 232.
See [the comparison](comparison/comparison.md) and
[errors by recording and annotation](comparison/errors_by_record_and_annotation.csv).
Both models performed substantially worse on the held-out split than on
validation. The concentration of errors by record shows why the pooled beat
count alone cannot establish confidence in the between-model difference.

The SNN averaged 312,063 estimated event-driven synaptic additions and
2,195,456 dense MACs per test beat. The baseline uses 8,772 dense MACs per
beat. The addition and MAC counts describe different execution assumptions.
Physical energy use was unmeasured.

- `best.pt`, `normalization.json`, and `config.json` provide the selected
  weights, training-only scaling and run configuration.
- `selection.json`, `history.csv` and `trials/` document the validation decision.
- `val/` and `test/` contain the shared runner's predictions, metrics and costs.
- `figures/` contains training spike diagnostics from the selected checkpoint.
- `artifact_sha256.json` records the packaged artifact hashes. CSV line endings
  were normalized and metric checkpoint paths were updated for this handoff.

The [reproducibility guide](../../docs/reproducibility.md) explains how to verify
this package, recover the original trial workflow and replay the matched
development baseline. The historical test predictions join to the official
manifest by `beat_id`.
