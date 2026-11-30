# RetailIQ

RetailIQ is a seven-day normalized-sales forecasting project using the FreshRetailNet-LT data.

## Notebooks

- [Initial Data Assessment](notebooks/Initial%20Data%20Assessment.ipynb)
- [EDA](notebooks/EDA.ipynb)
- [Feature Engineering](notebooks/Feature%20Engineering.ipynb)

## Forecasting pipeline

The command-line pipeline implements notebook-informed baselines, LightGBM, a PyTorch MLP, a dual-sequence PyTorch LSTM, and Optuna tuning. Tuning uses an early rolling week to search, intermediate weeks to select settings, and the latest two weeks as untouched comparison weeks. Untuned scorecards use those same latest weeks. The pipeline verifies identical target rows and actual values before writing metrics, and every model scores the same July 14–20, 2025 evaluation file after settings are chosen.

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
pipeline train mlp
pipeline tune mlp
pipeline train mlp_tuned
pipeline train lstm
pipeline tune lstm
pipeline train lstm_tuned
pipeline train all
pipeline train all --reevaluate
```

If a run is already saved, the command prints `Already trained` and skips it. Add `--retrain` to run it again. The same commands work as `python pipeline.py train lightgbm` if the `pipeline` console command is not on `PATH`. See [PIPELINE_COMMANDS.md](PIPELINE_COMMANDS.md) for options, future model statuses, and output paths. Each run writes a short scorecard and readable charts under `metrics/<model>/`. Compare validation scores only when their listed origins match and prediction coverage is 100%; use the held-out score as the final check. Model comparisons are manual for now. Metric definitions are in the gitignored `metrics/metrics_guide.md`.

`pipeline train all` runs all implemented standard models and their tuned counterparts (LightGBM, MLP, and LSTM). Completed runs are skipped unless `--retrain` is supplied. `pipeline train all --reevaluate` uses saved prediction CSVs to refresh scorecards and diagrams for every model with saved outputs; it does not train or tune. Reevaluation preserves the original prediction files and writes row-aligned copies with the `comparison_` prefix. It makes metric comparisons use the same rows, but it cannot remove validation-selection bias from older tuned runs.

The MLP reuses the safe engineered daily features. IDs are represented with learned embeddings, while numeric inputs and the target are scaled using training-fold statistics. The tuned MLP uses Optuna's seeded TPE sampler, always tests the standard settings first, and confirms finalists over later rolling weeks. The final evaluation week is never used for tuning. A tuning workflow can improve validation performance, but it cannot guarantee that an MLP will beat LightGBM; compare the saved scorecards objectively.

The LSTM combines those safe daily features with a gap-aware 28-day daily sequence and a seven-day sequence of historical four-hour sales shares and stock-status rates. It reads the nested hourly arrays from training data in batches, caches compact summaries under `datasets/processed/`, and never uses a target day's hourly arrays. Its Optuna tuner tests the standard configuration and confirms candidates on later rolling weeks. Whether it beats LightGBM must be decided from the matching validation scorecards.

## Project plan

