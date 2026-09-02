# Environments

Python environments on the JupyterHub server are **per-account**. This repo
lives in a shared folder, but the environments used to run it do not — each
person builds their own.

Follow the lab's standard setup:
<https://github.com/learlab/development-server/wiki/Using-JupyterHub#virtual-environments-in-python>

The short version:

```bash
conda create -n MY_ENV --clone base --yes   # --clone base gets CUDA torch + ipykernel
conda activate MY_ENV
```

Always include `ipykernel`, or the environment won't appear in the JupyterLab
kernel list. Anything installed into `base` itself is wiped when your session
restarts.

## Per-project requirements

Each active project directory carries its own `requirements.txt` and setup
instructions in its `README.md`. Start there rather than here.

**Current work:** [`src/modernbert-on-four-point-scale/`](src/modernbert-on-four-point-scale/README.md)
— training ModernBERT to score constructed responses on a 1-4 scale.

Other directories under `src/` (`bleurt/`, `mpnet/`, `decoder-models/`,
`ingest-data/`, `modernbert-on-multirc/`) are earlier lines of work, kept for
reference. They have no environment files and are not maintained.
