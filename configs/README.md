# Shared configurations

`role1_data_v1.json` is the actual merged Role 1 loader configuration: full data,
batch 64, seed 42, zero workers. The baseline reads counts and normalization from
the prepared data. Per-run configuration and source/data hashes are saved by
`baseline_train.py`; the portable final handoff is under `results/role3/`.
Do not edit an experiment's saved configuration after training.
