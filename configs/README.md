# Frozen configurations

`role1_data_v1.json` is the actual merged Role 1 loader configuration: full data,
batch 64, seed 42, zero workers. The baseline reads counts and normalization from
the prepared data. Per-run configuration and source/data hashes are saved by
`baseline_train.py`; the portable final handoff is under `results/role3/`.
`experimental_development_v1.json` defines the model-blind development split, input fingerprints and fixed evaluation budget. The optimized and efficiency candidate JSON files bind the principal model recipes to this protocol. `results/models/manifest.json` binds them to fitted checkpoint hashes.
