# RetailIQ

RetailIQ is a seven-day normalized-sales forecasting project using the FreshRetailNet-LT data.

## Notebooks

- [Initial Data Assessment](notebooks/Initial%20Data%20Assessment.ipynb)
- [EDA](notebooks/EDA.ipynb)
- [Feature Engineering](notebooks/Feature%20Engineering.ipynb)

## Forecasting pipeline

The command-line pipeline implements the notebook-informed baselines, a global LightGBM model, and LightGBM hyperparameter tuning. It uses chronological seven-day validation folds and scores the July 14–20, 2025 evaluation file only after model settings are chosen.

Install the dependencies and local command once:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Then run:

```powershell
pipeline train baselines
pipeline train lightgbm
pipeline tune lightgbm
```

If a run is already saved, the command prints `Already trained` and skips it. Add `--retrain` to run it again. The same commands work as `python pipeline.py train lightgbm` if the `pipeline` console command is not on `PATH`. See [PIPELINE_COMMANDS.md](PIPELINE_COMMANDS.md) for options, future model statuses, and output paths. Each run writes a short scorecard and readable charts under `metrics/<model>/`. Model comparisons are manual for now. Metric definitions are in the gitignored `metrics/metrics_guide.md`.

## Project plan

