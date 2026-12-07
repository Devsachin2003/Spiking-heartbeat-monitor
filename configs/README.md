# Frozen configurations

`role1_data_v1.json` records the historical loader settings for full data,
batch size 64, seed 42 and zero workers. The historical checkpoint,
normalization and source fingerprints are in [the baseline handoff](../results/role3/README.md).
`experimental_development_v1.json` defines the model-blind development split, input fingerprints and fixed evaluation budget. The optimized and efficiency candidate JSON files bind the principal model recipes to this protocol. `results/models/manifest.json` binds them to fitted checkpoint hashes.
