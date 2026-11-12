# Spiking-heartbeat-monitor
Energy-efficient ECG arrhythmia classification using Spiking Neural Networks (SNNs), benchmarked against conventional deep learning models.

## Current integration status

Role 3's baseline and shared-trainer software checks are prepared. Actual Role 1
data integration and real ECG results remain pending. The current shared trainer
saves final-epoch weights; the earlier validation-selection plan still needs
team coordination. See [Role 3 instructions](README_ROLE3.md).

## Project structure

```text
Spiking-heartbeat-monitor/
├── README.md
├── requirements.txt             # Current dependencies; extend as roles arrive
├── requirements_role3.txt       # Verified baseline/test dependencies
├── baseline.py                 # Role 3 model
├── baseline_train.py           # Role 3 entry point using shared fit()
├── train_eval.py                # Role 4 shared trainer
├── configs/                    # Actual agreed configs when supplied
├── notebooks/
│   └── baseline_demo.ipynb      # Imports modules; synthetic demonstration
├── tests/                      # Model and integration checks
├── docs/                       # Methods, handoff and Git workflow
├── verification/               # Software verification records
├── data/                       # Local only, ignored by Git
└── runs/                       # Generated artifacts, ignored by Git
    ├── baseline/
    │   ├── smoke/              # Created by a future real-data smoke run
    │   └── final/              # Created by a future agreed final run
    └── snn/                    # Role 2/4 artifacts when available
```

Role 1 and Role 2 modules will retain their actual teammate-provided names.
They are not yet in this checkout; do not create substitute implementations.
Empty ignored data/run directories will not appear in Git clones or source ZIPs.
Smoke/final run directories are not pre-created because the entry point refuses
to overwrite an existing run directory.

## Execution

From the repository root, use one Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python baseline_train.py --help
```

The command-line path is the reproducible training entry point. The optional
notebook demonstrates the same imported modules; see [notebook instructions](notebooks/README.md).
For actual loader arguments and pending dependencies, read [README_ROLE3.md](README_ROLE3.md).

Merge contributions as modules into this repository. A final combined notebook
may import both models and display shared evaluation results without duplicating
the model, preprocessing, or training implementations.
