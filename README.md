# Nonlinear Granger Causality

This repository contains the core code, selected notebooks, configuration files, and results-planning utilities for a senior thesis on nonlinear Granger-causal trading networks.

## Repository Layout

- `src/`: main Python pipeline and supporting modules
- `notebooks/`: exploratory and presentation notebooks
- `config/identity_rules/`: ticker alias and security exclusion rules used during preprocessing
- `results_planning/`: script for assembling comparative exhibits from completed run artifacts
- `environment-seniorthesis-pinned.yml`: pinned Conda environment for reproducibility

## Included Files

- `src/run_thesis_pipeline.py`: main end-to-end thesis pipeline, renamed from `test.py`
- `src/granger_trading_network_appendix_cell.py`: appendix/supporting pipeline logic
- `src/thesis_benchmark_utils.py`: benchmarking and comparison helpers
- `src/rnngrangerv3.py`: RNN-based nonlinear Granger implementation
- `notebooks/Granger Trading.ipynb`: trading workflow notebook
- `notebooks/Neural Granger Colab MLP.ipynb`: Colab notebook for the MLP variant
- `results_planning/generate_comparative_exhibits.py`: script to build comparative output tables/figures from completed runs

## What You Need To Reproduce The Thesis

This repository includes the core code and configuration, but full end-to-end reproduction also requires the cleaned input datasets and, if you want to replicate the final reported outputs exactly, the exported run artifacts.

At minimum, the pipeline expects access to files such as:

- cleaned stock panel data
- Fama-French factor data
- any referenced run manifests, tables, figures, and series if rebuilding thesis exhibits from prior runs

If those datasets are not committed publicly, document how to obtain them or place them in the expected project-relative locations before running the pipeline.

## Environment Setup

Create the Conda environment:

```bash
conda env create -f environment-seniorthesis-pinned.yml
conda activate seniorthesis
```

If you prefer Jupyter:

```bash
python -m ipykernel install --user --name seniorthesis
```

## Typical Usage

Run the main thesis pipeline:

```bash
python src/run_thesis_pipeline.py
```

Build comparative exhibits from completed outputs:

```bash
python results_planning/generate_comparative_exhibits.py
```

Open the notebooks if you want the interactive workflow:

- `notebooks/Granger Trading.ipynb`
- `notebooks/Neural Granger Colab MLP.ipynb`

## Recommended Public-Repo Additions

Before publishing, consider adding:

- a `.gitignore` for caches, checkpoints, and local editor files
- a `data/README.md` describing how to obtain non-public datasets
- selected final `tables/` and `figures/` if you want readers to inspect the headline results without rerunning the full pipeline

## Notes

This repository is organized to keep the public-facing materials cleaner than the original working thesis directory. It separates source code, notebooks, configuration, and results-planning utilities so another researcher can understand the workflow quickly and recreate the project with the required datasets.
