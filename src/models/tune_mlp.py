"""Use Optuna to tune an MLP and confirm promising settings over time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from src.data import RetailPanel
from src.evaluation import calculate_metrics
from src.models.mlp_model import (
    DEFAULT_PARAMETERS,
    MLPFoldFit,
    fit_prepared_fold,
    prepare_validation_fold,
)


# Each name represents a readable network shape. The default architecture is
# included so Optuna can compare wider, narrower, shallower, and deeper models.
ARCHITECTURES: dict[str, list[int]] = {
    "compact_128": [128],
    "compact_128_64": [128, 64],
    "medium_256": [256],
    "standard_256_128": [256, 128],
    "wide_512": [512],
    "wide_512_256": [512, 256],
    "deep_512_256_128": [512, 256, 128],
    "deep_256_128_64": [256, 128, 64],
    "very_wide_1024_512": [1024, 512],
    "very_deep_1024_512_256": [1024, 512, 256],
    "balanced_768_384_192": [768, 384, 192],
}


@dataclass
class FoldSummary:
    """Keep useful scores and predictions without retaining a trained network."""

    predictions: pd.DataFrame
    train_mae: float
    train_rmse: float
    best_epoch: int
    learning_curve: pd.DataFrame


def _default_architecture_name() -> str:
    """Find the Optuna architecture label that matches the standard MLP."""
    default_widths = DEFAULT_PARAMETERS["hidden_sizes"]
    for name, widths in ARCHITECTURES.items():
        if widths == default_widths:
            return name
    raise ValueError("The standard MLP architecture must be in ARCHITECTURES.")


def _suggest_parameters(trial: Any) -> dict[str, Any]:
    """Ask Optuna for one valid MLP configuration from the broad search space."""
    architecture = trial.suggest_categorical("architecture", list(ARCHITECTURES))
    return {
        "hidden_sizes": ARCHITECTURES[architecture].copy(),
        "activation": trial.suggest_categorical("activation", ["relu", "gelu"]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "embedding_multiplier": trial.suggest_float(
            "embedding_multiplier", 0.5, 1.75, step=0.25
        ),
        # The learning rate spans a 50-fold range, sampled on a log scale.
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.0001, 0.005, log=True
        ),
        "weight_decay": trial.suggest_categorical(
            "weight_decay", [0.0, 0.000001, 0.00001, 0.0001, 0.001, 0.01]
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [256, 512, 1024, 2048, 4096]
        ),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
    }


def _default_trial_parameters() -> dict[str, Any]:
    """Translate the standard MLP settings to Optuna's parameter names."""
    return {
        "architecture": _default_architecture_name(),
        "activation": DEFAULT_PARAMETERS["activation"],
        "dropout": DEFAULT_PARAMETERS["dropout"],
        "embedding_multiplier": DEFAULT_PARAMETERS["embedding_multiplier"],
        "learning_rate": DEFAULT_PARAMETERS["learning_rate"],
        "weight_decay": DEFAULT_PARAMETERS["weight_decay"],
        "batch_size": DEFAULT_PARAMETERS["batch_size"],
        "optimizer": DEFAULT_PARAMETERS["optimizer"],
    }


def _learning_rows(curve: pd.DataFrame, *, phase: str) -> list[dict[str, Any]]:
    """Label a fold's epoch scores so selected curves can share one chart."""
    rows = curve.to_dict("records")
    for row in rows:
        row["phase"] = phase
    return rows


def _summarize_fit(fit: MLPFoldFit) -> FoldSummary:
    """Keep the report outputs and let the large trained network be released."""
    return FoldSummary(
        predictions=fit.predictions,
        train_mae=fit.train_mae,
        train_rmse=fit.train_rmse,
        best_epoch=fit.best_epoch,
        learning_curve=fit.learning_curve.copy(),
    )


def tune_on_rolling_folds(
    panel: RetailPanel,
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

    Optuna's seeded TPE sampler uses the first-fold MAE as its search target.
    The exact standard MLP is enqueued first. Leading configurations and the
    standard MLP are then compared on intermediate weeks to select settings.
    The last two weeks are kept untouched until the selected model is scored.

    Feature preparation is shared within each fold, but preprocessing is still
    fitted on that fold's training rows. `eval.parquet` is used only at the end.
    """
    if number_of_trials < 1:
        raise ValueError("number_of_trials must be at least one.")
    if len(origins) < 5:
        raise ValueError(
            "MLP tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks."
        )

    # Import lazily so users who only train the standard MLP do not need Optuna
    # until they run the tuning command.
    try:
        import optuna
    except ImportError as error:
        raise ImportError(
            "Optuna is required for MLP tuning. Install project dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from error
    # The pipeline's tqdm bar already reports each trial; hide duplicate lines.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    search_origin = origins[0]
    search_fold = prepare_validation_fold(
        panel,
        search_origin,
        max_train_rows=search_max_train_rows,
        random_state=seed,
    )

    # Put the ordinary MLP into the candidate-selection group for reference.
    study = optuna.create_study(
        direction="minimize",
        study_name="retailiq_mlp_tuning",
        sampler=optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=min(10, max(5, number_of_trials // 3)),
            multivariate=True,
        ),
    )
    study.enqueue_trial(
        _default_trial_parameters(),
        user_attrs={"candidate_label": "standard_mlp"},
    )

    # Keep small learning curves for possible finalists, not every model or
    # prediction table. This avoids retaining many GPU models during a search.
    parameters_by_trial: dict[int, dict[str, Any]] = {}
    results_by_trial: dict[int, dict[str, Any]] = {}
    search_curves: dict[int, pd.DataFrame] = {}

    def objective(trial: Any) -> float:
        """Fit one trial on the first week and return its validation MAE."""
        parameters = _suggest_parameters(trial)
        trial_number = trial.number + 1  # Use friendly, one-based numbers in reports.
        is_default = trial.user_attrs.get("candidate_label") == "standard_mlp"

        fit = fit_prepared_fold(
            search_fold,
            parameters,
            max_epochs=min(max_epochs, 25),
            patience=patience,
            random_state=seed,
            model_name=f"MLP Optuna trial {trial_number}",
            show_progress=True,
        )
        metrics = calculate_metrics(fit.predictions)
        row = {
            "trial": trial_number,
            "optuna_trial": trial.number,
            "sampler": "TPE",
            "is_default": is_default,
            "architecture": trial.params["architecture"],
            "search_origin": search_origin.date().isoformat(),
            "search_mae": float(metrics["mae"]),
            "search_wape_pct": float(metrics["wape_pct"]),
            "search_train_mae": float(fit.train_mae),
            "search_best_epoch": int(fit.best_epoch),
            **parameters,
        }

        parameters_by_trial[trial_number] = parameters.copy()
        search_curves[trial_number] = fit.learning_curve.copy()
        results_by_trial[trial_number] = row
        trial.set_user_attr("progress_row", row)
        # Drop the reference to the trained network before the next trial.
        del fit
        return row["search_mae"]

    def update_progress(study: Any, trial: Any) -> None:
        """Update the caller's progress bar after each completed Optuna trial."""
        if search_progress_callback is not None:
            row = trial.user_attrs.get("progress_row")
            if row is not None:
                search_progress_callback(trial.number + 1, number_of_trials, row)

    # Sequential trials keep GPU memory bounded and make seeded results repeatable.
    study.optimize(
        objective,
        n_trials=number_of_trials,
        n_jobs=1,
        callbacks=[update_progress],
        show_progress_bar=False,
    )

    ranked_trials = sorted(
        results_by_trial,
        key=lambda trial_number: (
            results_by_trial[trial_number]["search_mae"],
            results_by_trial[trial_number]["search_wape_pct"],
        ),
    )
    shortlist = ranked_trials[:confirmation_candidates]
    default_trial = next(
        trial_number
        for trial_number, row in results_by_trial.items()
        if row["is_default"]
    )
    # Always include the ordinary MLP even if it did not rank in the top three.
    if default_trial not in shortlist:
        shortlist.append(default_trial)

    confirmation_origins = origins[1:-2]
    total_fits = len(shortlist) * len(confirmation_origins)
    completed_fits = 0
    confirmation_fits: dict[int, list[FoldSummary]] = {
        trial_number: [] for trial_number in shortlist
    }

    for origin in confirmation_origins:
        fold_data = prepare_validation_fold(
            panel,
            origin,
            max_train_rows=max_train_rows,
            random_state=seed,
        )
        for trial_number in shortlist:
            fit = fit_prepared_fold(
                fold_data,
                parameters_by_trial[trial_number],
                max_epochs=max_epochs,
                patience=patience,
                random_state=seed,
                model_name=f"MLP confirmation trial {trial_number}",
                show_progress=True,
            )
            summary = _summarize_fit(fit)
            del fit
            confirmation_fits[trial_number].append(summary)
            completed_fits += 1
            metrics = calculate_metrics(summary.predictions)
            if confirmation_progress_callback is not None:
                confirmation_progress_callback(
                    completed_fits,
                    total_fits,
                    {
                        "trial": trial_number,
                        "fold": origin.date().isoformat(),
                        "mae": metrics["mae"],
                    },
                )

    for trial_number, fits in confirmation_fits.items():
        combined = pd.concat(
            [fit.predictions for fit in fits], ignore_index=True
        )
        scores = calculate_metrics(combined)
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
        key=lambda trial_number: (
            results_by_trial[trial_number]["confirmation_mae"],
            results_by_trial[trial_number]["confirmation_wape_pct"],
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
        fold_data = prepare_validation_fold(
            panel,
            origin,
            max_train_rows=max_train_rows,
            random_state=seed,
        )
        fit = fit_prepared_fold(
            fold_data,
            selected_parameters,
            max_epochs=max_epochs,
            patience=patience,
            random_state=seed,
            model_name="MLP final comparison",
            show_progress=True,
        )
        selected_comparison_fits.append(_summarize_fit(fit))
        del fit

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
