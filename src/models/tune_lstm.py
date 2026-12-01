"""Optuna search and rolling-week confirmation for the retail LSTM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from src.data import RetailPanel
from src.evaluation import calculate_metrics
from src.models.lstm_model import (
    DEFAULT_PARAMETERS,
    MAX_DAILY_SEQUENCE_LENGTH,
    LSTMHourlyHistory,
    LSTMFoldFit,
    fit_prepared_fold,
    prepare_validation_fold,
)


@dataclass
class FoldSummary:
    """Keep report data while releasing the trial's trained network."""

    predictions: pd.DataFrame
    train_mae: float
    train_rmse: float
    best_epoch: int
    learning_curve: pd.DataFrame


def _suggest_parameters(trial: Any) -> dict[str, Any]:
    """Describe a broad set of plausible LSTM architectures and training rules."""
    return {
        # Look back from one week to eight weeks; the longest is prepared once
        # and shorter trials use only the most recent part of that same window.
        "sequence_length": trial.suggest_categorical(
            "sequence_length", [14, 28, 56]
        ),
        "daily_hidden_size": trial.suggest_categorical(
            "daily_hidden_size", [64, 128, 256]
        ),
        "hourly_hidden_size": trial.suggest_categorical(
            "hourly_hidden_size", [16, 32, 64]
        ),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "bidirectional": trial.suggest_categorical(
            "bidirectional", [False, True]
        ),
        "fusion_hidden_size": trial.suggest_categorical(
            "fusion_hidden_size", [128, 256, 512]
        ),
        "activation": trial.suggest_categorical("activation", ["relu", "gelu"]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "embedding_multiplier": trial.suggest_float(
            "embedding_multiplier", 0.5, 1.75, step=0.25
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.00005, 0.003, log=True
        ),
        "weight_decay": trial.suggest_categorical(
            "weight_decay", [0.0, 0.000001, 0.00001, 0.0001, 0.001, 0.01]
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [128, 256, 512, 1024]
        ),
        "optimizer": trial.suggest_categorical(
            "optimizer", ["adam", "adamw"]
        ),
    }


def _learning_rows(curve: pd.DataFrame, *, phase: str) -> list[dict[str, Any]]:
    """Add a label that separates search and confirmation learning curves."""
    rows = curve.to_dict("records")
    for row in rows:
        row["phase"] = phase
    return rows


def _summarize_fit(fit: LSTMFoldFit) -> FoldSummary:
    """Keep predictions and epoch history, but not model weights on the GPU."""
    return FoldSummary(
        predictions=fit.predictions,
        train_mae=fit.train_mae,
        train_rmse=fit.train_rmse,
        best_epoch=fit.best_epoch,
        learning_curve=fit.learning_curve.copy(),
    )


def tune_on_rolling_folds(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    origins: list[pd.Timestamp],
    number_of_trials: int,
    *,
    max_train_rows: int,
    search_max_train_rows: int,
    max_epochs: int,
    patience: int,
    seed: int,
    confirmation_candidates: int = 3,
    search_progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    confirmation_progress_callback: Callable[[int, int, dict[str, Any]], None]
    | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, list[FoldSummary]]:
    """Search, select on intermediate weeks, then score on untouched weeks.

    The first week is Optuna's search objective. Leading candidates and the
    default are confirmed on intermediate weeks to select settings. The
    selected model is then evaluated on the last two untouched comparison
    weeks. The final evaluation parquet is never part of this search.
    """
    if number_of_trials < 1:
        raise ValueError("number_of_trials must be at least one.")
    if len(origins) < 5:
        raise ValueError(
            "LSTM tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks."
        )

    try:
        import optuna
    except ImportError as error:
        raise ImportError(
            "Optuna is required for LSTM tuning. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from error
    # tqdm below is the one progress display; do not print a second per-trial log.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    search_origin = origins[0]
    search_fold = prepare_validation_fold(
        panel,
        history,
        search_origin,
        max_train_rows=search_max_train_rows,
        random_state=seed,
        max_sequence_length=MAX_DAILY_SEQUENCE_LENGTH,
    )
    study = optuna.create_study(
        direction="minimize",
        study_name="retailiq_lstm_tuning",
        sampler=optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=min(10, max(5, number_of_trials // 3)),
            multivariate=True,
        ),
    )
    study.enqueue_trial(
        DEFAULT_PARAMETERS,
        user_attrs={"candidate_label": "standard_lstm"},
    )

    parameters_by_trial: dict[int, dict[str, Any]] = {}
    results_by_trial: dict[int, dict[str, Any]] = {}
    search_curves: dict[int, pd.DataFrame] = {}

    def objective(trial: Any) -> float:
        """Fit one candidate on the search week and return its validation MAE."""
        parameters = _suggest_parameters(trial)
        trial_number = trial.number + 1
        is_default = trial.user_attrs.get("candidate_label") == "standard_lstm"
        fit = fit_prepared_fold(
            search_fold,
            parameters,
            max_epochs=min(max_epochs, 25),
            patience=patience,
            random_state=seed,
            model_name=f"LSTM Optuna trial {trial_number}",
            show_progress=True,
        )
        scores = calculate_metrics(fit.predictions)
        row = {
            "trial": trial_number,
            "optuna_trial": trial.number,
            "sampler": "TPE",
            "is_default": is_default,
            "search_origin": search_origin.date().isoformat(),
            "search_mae": float(scores["mae"]),
            "search_wape_pct": float(scores["wape_pct"]),
            "search_train_mae": float(fit.train_mae),
            "search_best_epoch": int(fit.best_epoch),
            **parameters,
        }
        parameters_by_trial[trial_number] = parameters.copy()
        search_curves[trial_number] = fit.learning_curve.copy()
        results_by_trial[trial_number] = row
        trial.set_user_attr("progress_row", row)
        del fit
        return row["search_mae"]

    def update_progress(study: Any, trial: Any) -> None:
        """Advance the CLI progress bar after a completed Optuna trial."""
        if search_progress_callback is not None:
            row = trial.user_attrs.get("progress_row")
            if row is not None:
                search_progress_callback(trial.number + 1, number_of_trials, row)

    # Run sequentially: this keeps one GPU model in memory and makes the seeded
    # sampler repeatable from run to run on the same software and hardware.
    study.optimize(
        objective,
        n_trials=number_of_trials,
        n_jobs=1,
        callbacks=[update_progress],
        show_progress_bar=False,
    )

    ranked_trials = sorted(
        results_by_trial,
        key=lambda number: (
            results_by_trial[number]["search_mae"],
            results_by_trial[number]["search_wape_pct"],
        ),
    )
    shortlist = ranked_trials[:confirmation_candidates]
    default_trial = next(
        number for number, row in results_by_trial.items() if row["is_default"]
    )
    if default_trial not in shortlist:
        shortlist.append(default_trial)

    confirmation_origins = origins[1:-2]
    total_fits = len(shortlist) * len(confirmation_origins)
    completed_fits = 0
    confirmation_fits: dict[int, list[FoldSummary]] = {
        number: [] for number in shortlist
    }

    for origin in confirmation_origins:
        fold = prepare_validation_fold(
            panel,
            history,
            origin,
            max_train_rows=max_train_rows,
            random_state=seed,
            max_sequence_length=MAX_DAILY_SEQUENCE_LENGTH,
        )
        for trial_number in shortlist:
            fit = fit_prepared_fold(
                fold,
                parameters_by_trial[trial_number],
                max_epochs=max_epochs,
                patience=patience,
                random_state=seed,
                model_name=f"LSTM confirmation trial {trial_number}",
                show_progress=True,
            )
            summary = _summarize_fit(fit)
            del fit
            confirmation_fits[trial_number].append(summary)
            completed_fits += 1
            scores = calculate_metrics(summary.predictions)
            if confirmation_progress_callback is not None:
                confirmation_progress_callback(
                    completed_fits,
                    total_fits,
                    {
                        "trial": trial_number,
                        "fold": origin.date().isoformat(),
                        "mae": float(scores["mae"]),
                    },
                )
        del fold

    for trial_number, fits in confirmation_fits.items():
        predictions = pd.concat(
            [fit.predictions for fit in fits], ignore_index=True
        )
        scores = calculate_metrics(predictions)
        results_by_trial[trial_number].update(
            {
                "confirmed": True,
                "confirmation_mae": float(scores["mae"]),
                "confirmation_wape_pct": float(scores["wape_pct"]),
                "confirmation_best_epochs": ",".join(
                    str(fit.best_epoch) for fit in fits
                ),
                "confirmation_folds": len(fits),
            }
        )

    selected_trial = min(
        shortlist,
        key=lambda number: (
            results_by_trial[number]["confirmation_mae"],
            results_by_trial[number]["confirmation_wape_pct"],
        ),
    )
    results_by_trial[selected_trial]["selected"] = True
    for row in results_by_trial.values():
        row.setdefault("confirmed", False)
        row.setdefault("selected", False)

    selected_parameters = parameters_by_trial[selected_trial].copy()
    comparison_origins = origins[-2:]
    selected_comparison_fits: list[FoldSummary] = []
    for origin in comparison_origins:
        fold = prepare_validation_fold(
            panel,
            history,
            origin,
            max_train_rows=max_train_rows,
            random_state=seed,
            max_sequence_length=MAX_DAILY_SEQUENCE_LENGTH,
        )
        fit = fit_prepared_fold(
            fold,
            selected_parameters,
            max_epochs=max_epochs,
            patience=patience,
            random_state=seed,
            model_name="LSTM final comparison",
            show_progress=True,
        )
        selected_comparison_fits.append(_summarize_fit(fit))
        del fit, fold

    comparison_predictions = pd.concat(
        [fit.predictions for fit in selected_comparison_fits], ignore_index=True
    )
    comparison_scores = calculate_metrics(comparison_predictions)
    results_by_trial[selected_trial].update(
        {
            "comparison_mae": float(comparison_scores["mae"]),
            "comparison_wape_pct": float(comparison_scores["wape_pct"]),
            "comparison_folds": len(selected_comparison_fits),
        }
    )
    search_results = pd.DataFrame(results_by_trial.values()).sort_values(
        ["selected", "confirmed", "confirmation_mae", "search_mae"],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    search_results["search_rank"] = (
        search_results["search_mae"].rank(method="min").astype(int)
    )

    learning_rows = _learning_rows(
        search_curves[selected_trial], phase="search"
    )
    for fit in confirmation_fits[selected_trial]:
        learning_rows.extend(_learning_rows(fit.learning_curve, phase="selection"))
    for fit in selected_comparison_fits:
        learning_rows.extend(_learning_rows(fit.learning_curve, phase="comparison"))

    return (
        selected_parameters,
        search_results,
        pd.DataFrame(learning_rows),
        selected_comparison_fits,
    )
