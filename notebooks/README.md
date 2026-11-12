# Demonstration notebooks

`baseline_demo.ipynb` imports the existing baseline and integration modules.
Run it from the repository root or this directory. Its executable cells verify
software behavior with synthetic inputs only; they do not train on ECG data.

For an interactive environment, install JupyterLab in the same Python environment
as the project (`python -m pip install jupyterlab`), then run
`python -m jupyterlab notebooks/baseline_demo.ipynb` from the repository root.
The command-line workflow does not require Jupyter.

Real-data execution and final metrics remain pending the shared loader and
training-protocol decision. Add demonstrations by importing the shared modules;
do not copy model or trainer implementations into notebooks.
