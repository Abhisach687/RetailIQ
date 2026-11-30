"""Search LightGBM settings and confirm promising choices across weeks."""

from __future__ import annotations

import random
from typing import Any

import pandas as pd

from src.data import RetailPanel
from src.evaluation import calculate_metrics
from src.models.lightgbm_model import DEFAULT_PARAMETERS, FoldFit, fit_validation_fold


# A deliberately broader but still understandable set of tree settings.
# Values include the current defaults so the search can compare against them.
SEARCH_SPACE: dict[str, list[Any]] = {
    "num_leaves": [15, 31, 47, 63, 95, 127],
    "max_depth": [-1, 4, 6, 8, 10, 12, 15],
    "n_estimators": [600, 900, 1_200, 1_600, 2_200],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.075, 0.1],
    "min_child_samples": [10, 20, 50, 100, 200, 500],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "subsample_freq": [0, 1, 3],
    "colsample_bytree": [0.5, 0.65, 0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
    "reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0],
    "min_split_gain": [0.0, 0.01, 0.05, 0.1, 0.2],
    "max_bin": [127, 255, 383],
}

DEFAULT_CANDIDATE = {
    name: DEFAULT_PARAMETERS[name] for name in SEARCH_SPACE
}


def _signature(candidate: dict[str, Any]) -> tuple[Any, ...]:
    """Make a stable key so random search does not repeat a configuration."""
    return tuple(candidate[name] for name in sorted(candidate))


def make_parameter_candidates(number_of_trials: int, seed: int) -> list[dict[str, Any]]:
    """Return the exact default first, followed by unique random settings."""
    if number_of_trials < 1:
        raise ValueError("number_of_trials must be at least one.")

    randomizer = random.Random(seed)
    candidates = [DEFAULT_CANDIDATE.copy()]
    signatures = {_signature(DEFAULT_CANDIDATE)}
    max_attempts = number_of_trials * 100
    attempts = 0

    while len(candidates) < number_of_trials and attempts < max_attempts:
        attempts += 1
        candidate = {
            name: randomizer.choice(values) for name, values in SEARCH_SPACE.items()
        }
        # A depth-limited tree cannot use more leaves than 2**depth.
        if candidate["max_depth"] > 0:
            allowed_leaves = [
                leaves
                for leaves in SEARCH_SPACE["num_leaves"]
                if leaves <= 2 ** candidate["max_depth"]
            ]
            candidate["num_leaves"] = randomizer.choice(allowed_leaves)
        signature = _signature(candidate)
        if signature not in signatures:
            signatures.add(signature)
            candidates.append(candidate)
    return candidates


def _loss_at_best_iteration(fit: FoldFit, split: str) -> float:
    """Read a model's L1 loss at the early-stopped iteration."""
    values = fit.evaluation_history.get(split, {}).get("l1", [])
    if not values:
        return float("nan")
    index = min(max(0, fit.best_iteration - 1), len(values) - 1)
    return float(values[index])


def _curve_rows(fit: FoldFit, origin: pd.Timestamp, phase: str) -> list[dict[str, Any]]:
    """Turn LightGBM's recorded L1 values into chart-friendly rows."""
    rows: list[dict[str, Any]] = []
    for split, metrics in fit.evaluation_history.items():
        losses = metrics.get("l1", [])
        rows.extend(
            {
                "fold": origin.date().isoformat(),
                "phase": phase,
                "iteration": iteration,
                "split": split,
                "loss": loss,
            }
            for iteration, loss in enumerate(losses, start=1)
        )
    return rows


def tune_on_rolling_folds(
    panel: RetailPanel,
    origins: list[pd.Timestamp],
    number_of_trials: int,
    *,
    max_train_rows: int,
    tune_max_train_rows: int,
    seed: int,
    confirmation_candidates: int = 5,
    search_progress_callback=None,
    confirmation_progress_callback=None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, list[FoldFit]]:
    """Search, select on intermediate weeks, then score on untouched weeks.

    The earliest week ranks candidates. The next weeks choose among the top
    candidates and the exact defaults. The latest two weeks are held aside
    until settings are fixed, so their scores are a fair comparison with
    untuned models. The final evaluation parquet remains untouched as well.
    """
    if len(origins) < 5:
        raise ValueError(
            "LightGBM tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks."
        )

    candidates = make_parameter_candidates(number_of_trials, seed)
    result_by_trial: dict[int, dict[str, Any]] = {}
    search_fits: dict[int, FoldFit] = {}

    # Stage 1: run the broad search on the earliest rolling week.
    search_origin = origins[0]
    for trial, candidate in enumerate(candidates, start=1):
        fit = fit_validation_fold(
            panel,
            search_origin,
            {**DEFAULT_PARAMETERS, **candidate},
            max_train_rows=tune_max_train_rows,
            random_state=seed,
            early_stopping_rounds=100,
            log_period=0,
        )
        metrics = calculate_metrics(fit.predictions)
        row = {
            "trial": trial,
            "is_default": trial == 1,
            "search_origin": search_origin.date().isoformat(),
            "search_mae": metrics["mae"],
            "search_wape_pct": metrics["wape_pct"],
            "best_iteration": fit.best_iteration,
            "search_train_l1_at_best": _loss_at_best_iteration(fit, "training"),
            "search_validation_l1_at_best": _loss_at_best_iteration(fit, "validation"),
            **candidate,
        }
        row["search_l1_gap"] = (
            row["search_validation_l1_at_best"] - row["search_train_l1_at_best"]
        )
        result_by_trial[trial] = row
        search_fits[trial] = fit
        if search_progress_callback is not None:
            search_progress_callback(trial, len(candidates), row)

    # Keep only the first few search leaders, but always keep the default.
    early_ranked = sorted(
        result_by_trial,
        key=lambda trial: (
            result_by_trial[trial]["search_mae"],
            result_by_trial[trial]["search_wape_pct"],
            result_by_trial[trial]["search_validation_l1_at_best"],
        ),
    )
    shortlist = early_ranked[:confirmation_candidates]
    if 1 not in shortlist:
        shortlist.append(1)

    # Stage 2: choose a candidate using only intermediate validation weeks.
    confirmation_origins = origins[1:-2]
    total_confirmation_fits = len(shortlist) * len(confirmation_origins)
    completed_confirmation_fits = 0
    confirmation_fits_by_trial: dict[int, list[FoldFit]] = {}
    confirmation_loss_by_trial: dict[int, list[float]] = {}

    for trial in shortlist:
        candidate = candidates[trial - 1]
        fits: list[FoldFit] = []
        for origin in confirmation_origins:
            fit = fit_validation_fold(
                panel,
                origin,
                {**DEFAULT_PARAMETERS, **candidate},
                max_train_rows=max_train_rows,
                random_state=seed,
                early_stopping_rounds=100,
                log_period=0,
            )
            fits.append(fit)
            confirmation_loss_by_trial.setdefault(trial, []).append(
                _loss_at_best_iteration(fit, "validation")
            )
            completed_confirmation_fits += 1
            fold_metrics = calculate_metrics(fit.predictions)
            if confirmation_progress_callback is not None:
                confirmation_progress_callback(
                    completed_confirmation_fits,
                    total_confirmation_fits,
                    {
                        "trial": trial,
                        "fold": origin.date().isoformat(),
                        "mae": fold_metrics["mae"],
                    },
                )
        confirmation_fits_by_trial[trial] = fits
        combined_metrics = calculate_metrics(
            pd.concat([fit.predictions for fit in fits], ignore_index=True)
        )
        result_by_trial[trial].update(
            {
                "confirmed": True,
                "confirmation_mae": combined_metrics["mae"],
                "confirmation_wape_pct": combined_metrics["wape_pct"],
                "confirmation_l1_at_best": float(
                    pd.Series(confirmation_loss_by_trial[trial]).mean()
                ),
                "confirmation_folds": len(fits),
            }
        )

    # The exact default is always confirmed, providing a same-week selection
    # reference. These weeks are not used for the reported comparison score.
    selected_trial = min(
        shortlist,
        key=lambda trial: (
            result_by_trial[trial]["confirmation_mae"],
            result_by_trial[trial]["confirmation_wape_pct"],
            result_by_trial[trial]["confirmation_l1_at_best"],
        ),
    )
    result_by_trial[selected_trial]["selected"] = True
    for trial, row in result_by_trial.items():
        row.setdefault("confirmed", False)
        row.setdefault("selected", False)

    selected_parameters = candidates[selected_trial - 1].copy()
    comparison_origins = origins[-2:]
    selected_comparison_fits: list[FoldFit] = []
    for origin in comparison_origins:
        fit = fit_validation_fold(
            panel,
            origin,
            {**DEFAULT_PARAMETERS, **selected_parameters},
            max_train_rows=max_train_rows,
            random_state=seed,
            early_stopping_rounds=100,
            log_period=0,
        )
        selected_comparison_fits.append(fit)

    comparison_predictions = pd.concat(
        [fit.predictions for fit in selected_comparison_fits], ignore_index=True
    )
    comparison_metrics = calculate_metrics(comparison_predictions)
    result_by_trial[selected_trial].update(
        {
            "comparison_mae": comparison_metrics["mae"],
            "comparison_wape_pct": comparison_metrics["wape_pct"],
            "comparison_folds": len(selected_comparison_fits),
        }
    )

    results = pd.DataFrame(result_by_trial.values()).sort_values(
        ["selected", "confirmed", "confirmation_mae", "search_mae"],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    results["search_rank"] = results["search_mae"].rank(method="min").astype(int)

    curve_rows = _curve_rows(search_fits[selected_trial], search_origin, "search")
    for origin, fit in zip(
        confirmation_origins, confirmation_fits_by_trial[selected_trial]
    ):
        curve_rows.extend(_curve_rows(fit, origin, "selection"))
    for origin, fit in zip(comparison_origins, selected_comparison_fits):
        curve_rows.extend(_curve_rows(fit, origin, "comparison"))

    return (
        selected_parameters,
        results,
        pd.DataFrame(curve_rows),
        selected_comparison_fits,
    )
