"""Command-line entry point for RetailIQ model training and evaluation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data import (
    RetailPanel,
    get_validation_origins,
    load_dataset,
    validate_datasets,
)
from src.evaluation import write_model_report
from src.models.baselines import BASELINE_NAMES, forecast_baselines
from src.models.lightgbm_model import (
    DEFAULT_PARAMETERS,
    FoldFit,
    fit_final_model,
    fit_validation_fold,
)
from src.models.tune_lightgbm import tune_on_rolling_folds


PLANNED_MODELS = [
    "baselines",
    "lightgbm",
    "lightgbm_tuned",
    "lstm",
    "tft",
    "timesfm",
    "ensemble",
]


def load_run_data(data_dir: Path) -> tuple[pd.DataFrame, RetailPanel]:
    """Read the two parquet files and verify their chronological contract."""
    paths = [data_dir / "train.parquet", data_dir / "eval.parquet"]
    frames: list[pd.DataFrame] = []
    for path in tqdm(paths, desc="Loading datasets", unit="file"):
        if not path.exists():
            raise FileNotFoundError(f"Could not find dataset file: {path}")
        frames.append(load_dataset(path))
    train, evaluation = frames
    validate_datasets(train, evaluation)
    panel = RetailPanel(train)
    print(
        f"Loaded {len(train):,} training rows across {panel.number_of_series:,} "
        f"series ({panel.start_date.date()} to {panel.end_date.date()})."
    )
    print(
        f"Held-out evaluation: {len(evaluation):,} observed rows "
        f"({evaluation['dt'].min().date()} to {evaluation['dt'].max().date()})."
    )
    del train
    return evaluation, panel


def _run_baselines(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
) -> None:
    """Create rolling forecasts and final evaluation scores for each baseline."""
    by_model: dict[str, list[pd.DataFrame]] = {name: [] for name in BASELINE_NAMES}
    for origin in tqdm(origins, desc="Scoring baseline folds", unit="fold"):
        targets = panel.frame.loc[
            (panel.frame["dt"] > origin)
            & (panel.frame["dt"] <= origin + pd.Timedelta("7 days"))
        ]
        fold = forecast_baselines(panel, targets, origin)
        for name in BASELINE_NAMES:
            by_model[name].append(fold.loc[fold["model"] == name].copy())

    holdout_all = forecast_baselines(panel, evaluation, panel.end_date)
    for name in BASELINE_NAMES:
        validation = pd.concat(by_model[name], ignore_index=True)
        holdout = holdout_all.loc[holdout_all["model"] == name].copy()
        metrics = write_model_report(
            name,
            validation,
            holdout,
            notes=[
                "Forecast rules use only observations on or before each forecast origin.",
                "A missing rule value falls back to the last observed sale, prior-week mean, then the training median.",
                "Fallback counts are included so users can see when the original rule was unavailable.",
            ],
            output_root=metrics_dir,
        )
        print(
            f"{name}: rolling MAE={metrics['validation']['mae']:.4f}, "
            f"WAPE={metrics['validation']['wape_pct']:.2f}%"
        )


def _ensure_baselines(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    retrain: bool,
) -> None:
    """Reuse saved baseline outputs unless this run explicitly forces training."""
    if not retrain and _baselines_already_trained(metrics_dir):
        print("Already trained: baselines")
        return
    _run_baselines(panel, evaluation, origins, metrics_dir)


def _feature_importance(fits: list[FoldFit]) -> pd.DataFrame:
    """Average gain scores across fitted folds for a stable feature summary."""
    if not fits:
        return pd.DataFrame(columns=["feature", "gain"])
    joined = pd.concat(
        [fit.feature_importance for fit in fits],
        keys=range(len(fits)),
        names=["fold", "row"],
    ).reset_index()
    return (
        joined.groupby("feature", as_index=False)["gain"]
        .mean()
        .sort_values("gain", ascending=False)
    )


def _learning_curve_frame(fits: list[FoldFit], origins: list[pd.Timestamp]) -> pd.DataFrame:
    """Collect L1 training/validation loss at each boosting iteration."""
    rows: list[dict[str, Any]] = []
    for fold_number, fit in enumerate(fits):
        fold_name = origins[fold_number].date().isoformat()
        for split, metrics in fit.evaluation_history.items():
            losses = metrics.get("l1", [])
            rows.extend(
                {
                    "fold": fold_name,
                    "iteration": iteration,
                    "split": split,
                    "loss": loss,
                }
                for iteration, loss in enumerate(losses, start=1)
            )
    return pd.DataFrame(rows)


def _save_model_artifact(
    name: str,
    model: Any,
    categories: dict[str, list[int]],
    parameters: dict[str, Any],
) -> Path:
    """Keep the final fitted model and the category schema together."""
    import joblib

    output = Path("saved_models")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.joblib"
    joblib.dump(
        {
            "model": model,
            "categories": categories,
            "feature_columns": [
                "city_id", "store_id", "product_id", "management_group_id",
                "first_category_id", "second_category_id", "third_category_id",
                "horizon_day", "weekday_sin", "weekday_cos", "year_sin", "year_cos",
                "sales_lag_1d", "sales_lag_7d", "sales_lag_14d", "sales_lag_28d",
                "sales_mean_prev_7d", "observed_days_prev_7d",
                "stockout_hours_mean_prev_7d",
            ],
            "parameters": parameters,
        },
        path,
    )
    return path


def _already_trained(model_name: str, metrics_dir: Path) -> bool:
    """Check for the files that show a complete model run is already saved."""
    report = metrics_dir / model_name / "metrics.md"
    validation = metrics_dir / model_name / "validation_predictions.csv"
    holdout = metrics_dir / model_name / "holdout_predictions.csv"
    if not all(path.exists() for path in (report, validation, holdout)):
        return False

    # Rule-based baselines have no fitted model file.
    if model_name in BASELINE_NAMES:
        return True

    artifact = Path("saved_models") / f"{model_name}.joblib"
    return artifact.exists()


def _baselines_already_trained(metrics_dir: Path) -> bool:
    """Baselines count as complete only when all three reports are present."""
    return all(_already_trained(name, metrics_dir) for name in BASELINE_NAMES)


def _run_lightgbm(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    max_train_rows: int,
    seed: int,
) -> None:
    """Fit LightGBM on chronological folds, then evaluate once on held-out data."""
    fits: list[FoldFit] = []
    for origin in tqdm(origins, desc="Training LightGBM folds", unit="fold"):
        fits.append(
            fit_validation_fold(
                panel,
                origin,
                DEFAULT_PARAMETERS,
                max_train_rows=max_train_rows,
                random_state=seed,
                early_stopping_rounds=100,
                log_period=100,
            )
        )

    validation = pd.concat([fit.predictions for fit in fits], ignore_index=True)
    selected_iterations = [fit.best_iteration for fit in fits]
    final_parameters = DEFAULT_PARAMETERS.copy()
    final_parameters["n_estimators"] = max(50, int(statistics.median(selected_iterations)))
    final_model, categories, holdout, _ = fit_final_model(
        panel,
        evaluation,
        final_parameters,
        max_train_rows=max_train_rows,
        random_state=seed,
    )
    artifact = _save_model_artifact("lightgbm", final_model, categories, final_parameters)

    train_metrics = {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
    report_metrics = write_model_report(
        "lightgbm",
        validation,
        holdout,
        notes=[
            "One pooled LightGBM model predicts all seven forecast days, with horizon day as an input.",
            "Identifier columns are treated as categorical values. The target is the original normalized sale_amount.",
            "Exact-date lags and rolling summaries use only history before each forecast origin. Missing dates remain NaN.",
            f"Each fit uses at most {max_train_rows:,} sampled training rows (0 means all eligible rows).",
            f"Rolling-fold best iterations: {selected_iterations}; final fit uses their median ({final_parameters['n_estimators']}).",
            f"Final fitted artifact and category schema: {artifact}",
            "The July 14–20 evaluation file was used only after model settings were chosen from earlier rolling folds.",
        ],
        output_root=metrics_dir,
        train_metrics=train_metrics,
        parameters=final_parameters,
        feature_importance=_feature_importance(fits),
        learning_curve=_learning_curve_frame(fits, origins),
    )
    print(
        f"lightgbm: rolling MAE={report_metrics['validation']['mae']:.4f}, "
        f"WAPE={report_metrics['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={report_metrics['holdout']['wape_pct']:.2f}%"
    )


def _run_tuned_lightgbm(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    number_of_trials: int,
    max_train_rows: int,
    tune_max_train_rows: int,
    seed: int,
) -> None:
    """Search settings and choose only a candidate that beats the default on later weeks."""
    if len(origins) < 2:
        raise ValueError("LightGBM tuning needs at least two rolling folds.")

    from tqdm.auto import tqdm as progress_bar

    trial_bar = progress_bar(
        total=number_of_trials, desc="Searching LightGBM", unit="trial"
    )
    confirmation_bar = progress_bar(
        desc="Confirming top settings", unit="fold"
    )

    def update_progress(trial: int, total: int, row: dict[str, Any]) -> None:
        trial_bar.set_postfix(
            val_mae=f"{row['search_mae']:.3f}",
            val_l1=f"{row['search_validation_l1_at_best']:.3f}",
            best_iter=row.get("best_iteration", "n/a"),
        )
        trial_bar.update(1)

    def update_confirmation(done: int, total: int, row: dict[str, Any]) -> None:
        if confirmation_bar.total != total:
            confirmation_bar.total = total
            confirmation_bar.refresh()
        confirmation_bar.set_postfix(
            trial=row["trial"],
            fold=row["fold"],
            val_mae=f"{row['mae']:.3f}",
        )
        confirmation_bar.update(1)

    try:
        selected_parameters, search_results, tuning_curve, fits = tune_on_rolling_folds(
            panel,
            origins,
            number_of_trials,
            max_train_rows=max_train_rows,
            tune_max_train_rows=tune_max_train_rows,
            seed=seed,
            search_progress_callback=update_progress,
            confirmation_progress_callback=update_confirmation,
        )
    finally:
        trial_bar.close()
        confirmation_bar.close()

    scoring_origins = origins[1:]
    validation = pd.concat([fit.predictions for fit in fits], ignore_index=True)
    validation["model"] = "lightgbm_tuned"
    selected_iterations = [fit.best_iteration for fit in fits]
    final_parameters = DEFAULT_PARAMETERS.copy()
    final_parameters.update(selected_parameters)
    final_parameters["n_estimators"] = max(50, int(statistics.median(selected_iterations)))
    final_model, categories, holdout, _ = fit_final_model(
        panel,
        evaluation,
        final_parameters,
        max_train_rows=max_train_rows,
        random_state=seed,
    )
    artifact = _save_model_artifact("lightgbm_tuned", final_model, categories, final_parameters)

    # Add context to the search table without mixing its tuning week into the
    # later-fold validation scores in the main report.
    search_results["selection_rule"] = (
        "confirm first-week top settings plus exact defaults on later weeks; "
        "select lowest confirmed MAE, then WAPE and L1"
    )
    selected_trial = search_results.iloc[0]
    selected_label = "untuned defaults" if selected_trial["is_default"] else "tuned settings"
    train_metrics = {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
    report_metrics = write_model_report(
        "lightgbm_tuned",
        validation,
        holdout,
        notes=[
            f"Searched {number_of_trials} settings, including the exact untuned defaults, on {origins[0].date()}.",
            f"Confirmed the top search settings and the untuned defaults on the same later weeks: {[origin.date().isoformat() for origin in scoring_origins]}.",
            "The selected settings have the lowest confirmed MAE, so their rolling MAE cannot be worse than the untuned defaults on these same weeks.",
            f"Selected settings: {json.dumps(selected_parameters, sort_keys=True)}",
            f"Confirmation fits use at most {max_train_rows:,} sampled rows; search fits use at most {tune_max_train_rows:,} rows.",
            "The held-out evaluation file was not used to select or confirm settings.",
            f"Later-fold best iterations: {selected_iterations}; final fit uses their median ({final_parameters['n_estimators']}).",
            f"Final fitted artifact and category schema: {artifact}",
        ],
        output_root=metrics_dir,
        train_metrics=train_metrics,
        parameters=final_parameters,
        tuning_results=search_results,
        feature_importance=_feature_importance(fits),
        learning_curve=tuning_curve,
    )
    print(
        f"Tuning selected {selected_label}: confirmed MAE="
        f"{selected_trial['confirmation_mae']:.4f}"
    )
    print(
        f"lightgbm_tuned: later-fold MAE={report_metrics['validation']['mae']:.4f}, "
        f"WAPE={report_metrics['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={report_metrics['holdout']['wape_pct']:.2f}%"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Train and evaluate RetailIQ seven-day sales forecasting models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a model or score a baseline.")
    train.add_argument("model", help="Model name; use `pipeline models` to list candidates.")
    train.add_argument("--folds", type=int, default=3, help="Recent rolling validation weeks (default: 3).")
    train.add_argument("--max-train-rows", type=int, default=1_000_000, help="Rows per LightGBM fit; use 0 for all rows.")
    train.add_argument("--tune-max-train-rows", type=int, default=1_000_000, help="Rows per tuning trial (default: 1,000,000).")
    train.add_argument("--trials", type=int, default=30, help="Random settings to search, including the default candidate.")
    train.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    train.add_argument("--retrain", action="store_true", help="Train again even when saved results already exist.")
    train.add_argument("--data-dir", type=Path, default=Path("datasets/raw"))
    train.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    tune = subparsers.add_parser("tune", help="Tune an implemented model on rolling validation data.")
    tune.add_argument("model", help="Currently implemented tuner: lightgbm.")
    tune.add_argument("--folds", type=int, default=3)
    tune.add_argument("--trials", type=int, default=30, help="Random settings to search, including the default candidate.")
    tune.add_argument("--max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--tune-max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--seed", type=int, default=42)
    tune.add_argument("--retrain", action="store_true", help="Tune and train again even when saved results already exist.")
    tune.add_argument("--data-dir", type=Path, default=Path("datasets/raw"))
    tune.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    subparsers.add_parser("compare", help="Model comparison is planned; compare model scorecards manually for now.")

    subparsers.add_parser("models", help="List planned model commands and implementation status.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse a command and run the corresponding experiment."""
    args = _parser().parse_args(argv)
    if args.command == "models":
        implemented = {"baselines", "lightgbm", "lightgbm_tuned"}
        for name in PLANNED_MODELS:
            status = "Implemented" if name in implemented else "Not implemented yet"
            if name == "lightgbm_tuned":
                status += " (run `pipeline tune lightgbm`)"
            print(f"{name}: {status}")
        return 0

    if args.command == "compare":
        print("Not implemented yet. Compare the metrics.md files in metrics/<model>/ manually.")
        return 0

    if args.command == "train" and args.model not in PLANNED_MODELS and args.model != "all":
        print(f"Unknown model: {args.model}. Run `pipeline models` to list planned models.")
        return 2
    if args.command == "tune" and args.model != "lightgbm":
        if args.model in PLANNED_MODELS:
            print(f"Tuning {args.model}: Not implemented yet")
            return 0
        print(f"Unknown model: {args.model}. Run `pipeline models` to list planned models.")
        return 2

    if args.command == "train" and args.model not in (
        "baselines", "lightgbm", "lightgbm_tuned", "all"
    ):
        print(f"Training {args.model}: Not implemented yet")
        return 0

    # A complete saved run is reused unless the user explicitly asks to train again.
    if args.command == "train" and args.model != "all" and not args.retrain:
        if args.model == "baselines" and _baselines_already_trained(args.metrics_dir):
            print("Already trained: baselines")
            return 0
        if args.model in ("lightgbm", "lightgbm_tuned") and _already_trained(
            args.model, args.metrics_dir
        ):
            print(f"Already trained: {args.model}")
            return 0
    if args.command == "tune" and not args.retrain and _already_trained(
        "lightgbm_tuned", args.metrics_dir
    ):
        print("Already trained: lightgbm_tuned")
        return 0

    data_dir = args.data_dir
    metrics_dir = args.metrics_dir
    evaluation, panel = load_run_data(data_dir)
    origins = get_validation_origins(panel.frame, evaluation, args.folds)
    print("Rolling validation origins:", ", ".join(day.date().isoformat() for day in origins))

    if args.command == "train":
        if args.model == "baselines":
            _ensure_baselines(
                panel, evaluation, origins, metrics_dir, retrain=args.retrain
            )
        if args.model == "lightgbm":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            _run_lightgbm(
                panel,
                evaluation,
                origins,
                metrics_dir,
                max_train_rows=args.max_train_rows,
                seed=args.seed,
            )
        if args.model == "lightgbm_tuned":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            _run_tuned_lightgbm(
                panel,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=args.trials,
                max_train_rows=args.max_train_rows,
                tune_max_train_rows=args.tune_max_train_rows,
                seed=args.seed,
            )
        if args.model == "all":
            _ensure_baselines(
                panel, evaluation, origins, metrics_dir, retrain=args.retrain
            )
            if args.retrain or not _already_trained("lightgbm", metrics_dir):
                _run_lightgbm(
                    panel,
                    evaluation,
                    origins,
                    metrics_dir,
                    max_train_rows=args.max_train_rows,
                    seed=args.seed,
                )
            else:
                print("Already trained: lightgbm")

            if args.retrain or not _already_trained("lightgbm_tuned", metrics_dir):
                _run_tuned_lightgbm(
                    panel,
                    evaluation,
                    origins,
                    metrics_dir,
                    number_of_trials=args.trials,
                    max_train_rows=args.max_train_rows,
                    tune_max_train_rows=args.tune_max_train_rows,
                    seed=args.seed,
                )
            else:
                print("Already trained: lightgbm_tuned")

            for name in ("lstm", "tft", "timesfm", "ensemble"):
                print(f"Training {name}: Not implemented yet")
        return 0

    if args.command == "tune":
        _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
        _run_tuned_lightgbm(
            panel,
            evaluation,
            origins,
            metrics_dir,
            number_of_trials=args.trials,
            max_train_rows=args.max_train_rows,
            tune_max_train_rows=args.tune_max_train_rows,
            seed=args.seed,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
