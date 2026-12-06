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
    rows_for_window,
    validate_datasets,
)
from src.evaluation import ROW_KEYS, normalize_date_keys, write_model_report
from src.models.baselines import BASELINE_NAMES, forecast_baselines
from src.models.lightgbm_model import (
    DEFAULT_PARAMETERS,
    FoldFit,
    fit_final_model,
    fit_validation_fold,
)
from src.models.tune_lightgbm import tune_on_rolling_folds
from src.models.mlp_model import (
    DEFAULT_PARAMETERS as MLP_DEFAULT_PARAMETERS,
    MLPFoldFit,
    fit_final_model as fit_final_mlp,
    fit_validation_fold as fit_mlp_validation_fold,
)
from src.models.tune_mlp import tune_on_rolling_folds as tune_mlp_on_rolling_folds
from src.models.lstm_model import (
    DEFAULT_PARAMETERS as LSTM_DEFAULT_PARAMETERS,
    LSTMHourlyHistory,
    fit_final_model as fit_final_lstm,
    fit_validation_fold as fit_lstm_validation_fold,
    load_hourly_history as load_lstm_hourly_history,
    save_artifact as save_lstm_artifact,
)
from src.models.tune_lstm import tune_on_rolling_folds as tune_lstm_on_rolling_folds
from src.models.timesfm3_model import (
    checkpoint_is_downloaded as timesfm3_checkpoint_is_downloaded,
    evaluate_timesfm3,
)
from src.model_comparison import generate_model_comparison


PLANNED_MODELS = [
    "baselines",
    "lightgbm",
    "lightgbm_tuned",
    "mlp",
    "mlp_tuned",
    "lstm",
    "lstm_tuned",
    "timesfm3",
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
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    for origin in tqdm(scoring_origins, desc="Scoring baseline folds", unit="fold"):
        targets = rows_for_window(panel.frame, origin)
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
            expected_validation=expected_validation,
            expected_holdout=evaluation,
        )
        print(
            f"{name}: rolling MAE={metrics['validation']['mae']:.4f}, "
            f"WAPE={metrics['validation']['wape_pct']:.2f}%"
        )


def _comparison_origins(origins: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """Return the latest two weeks reserved for final model comparison.

    Hyperparameter tuning uses earlier weeks to search and select settings.
    These later weeks are kept untouched until the selected model is scored.
    Untuned models use this same pair of weeks for their scorecards.
    """
    return origins[-2:]


def _selection_origins(origins: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """Return intermediate weeks used to choose between tuning candidates."""
    if len(origins) < 5:
        raise ValueError(
            "Tuning requires at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks."
        )
    return origins[1:-2]


def _expected_validation_rows(
    panel: RetailPanel,
    origins: list[pd.Timestamp],
) -> pd.DataFrame:
    """List the exact observed targets each model must score for comparison."""
    expected_folds: list[pd.DataFrame] = []
    for origin in origins:
        rows = rows_for_window(panel.frame, origin)
        expected = rows[["city_id", "store_id", "product_id", "dt", "sale_amount"]].copy()
        expected["fold_origin"] = origin
        expected.rename(columns={"sale_amount": "actual"}, inplace=True)
        expected_folds.append(expected)
    if not expected_folds:
        raise ValueError("At least one shared rolling validation week is required.")
    return pd.concat(expected_folds, ignore_index=True)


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

    if model_name == "timesfm3":
        return timesfm3_checkpoint_is_downloaded(
            Path("saved_models") / "timesfm3"
        )

    extension = ".pt" if model_name in {"mlp", "mlp_tuned", "lstm", "lstm_tuned"} else ".joblib"
    artifact = Path("saved_models") / f"{model_name}{extension}"
    return artifact.exists()


def _all_models_already_trained(metrics_dir: Path) -> bool:
    """Return whether every planned model has a complete saved run."""
    return _baselines_already_trained(metrics_dir) and all(
        _already_trained(name, metrics_dir)
        for name in PLANNED_MODELS
        if name != "baselines"
    )


def _read_saved_predictions(
    path: Path,
    row_keys: list[str],
    split_name: str,
) -> pd.DataFrame:
    """Read and validate one model's saved forecast rows for reevaluation."""
    predictions = pd.read_csv(path)
    required = [*row_keys, "actual", "prediction"]
    missing = [column for column in required if column not in predictions.columns]
    if missing:
        raise ValueError(
            f"{path} cannot be reevaluated; missing required columns: {missing}."
        )
    predictions = normalize_date_keys(predictions, row_keys)
    if predictions.duplicated(row_keys).any():
        raise ValueError(f"{path} contains duplicate {split_name} prediction rows.")
    return predictions


def _align_saved_predictions(
    frames: dict[str, pd.DataFrame],
    row_keys: list[str],
    split_name: str,
) -> tuple[dict[str, pd.DataFrame], list[str], list[dict[str, Any]]]:
    """Keep only identical target rows that every model predicted successfully."""
    if not frames:
        raise ValueError(f"No saved {split_name} predictions were found.")

    common_origins: list[str] = []
    filtered_frames = frames
    if "fold_origin" in row_keys:
        origin_sets = [
            set(frame["fold_origin"].dt.strftime("%Y-%m-%d"))
            for frame in frames.values()
        ]
        common_origins = sorted(set.intersection(*origin_sets))
        if not common_origins:
            raise ValueError(
                "The saved models do not share any rolling validation origins. "
                "Use the same --folds setting when training models before reevaluating."
            )
        allowed_origins = pd.to_datetime(common_origins)
        filtered_frames = {
            name: frame.loc[frame["fold_origin"].isin(allowed_origins)].copy()
            for name, frame in frames.items()
        }

    # First intersect target-row keys so every model is scored on the same rows.
    shared_keys = next(iter(filtered_frames.values()))[row_keys].copy()
    for frame in list(filtered_frames.values())[1:]:
        shared_keys = shared_keys.merge(
            frame[row_keys],
            on=row_keys,
            how="inner",
            validate="one_to_one",
        )
    if shared_keys.empty:
        raise ValueError(
            f"The saved models have no identical {split_name} target rows to compare."
        )

    # Check actual labels before dropping any rows with missing predictions.
    reference_name = next(iter(filtered_frames))
    reference = filtered_frames[reference_name][[*row_keys, "actual"]].merge(
        shared_keys, on=row_keys, how="inner", validate="one_to_one"
    )
    reference_actual = reference["actual"].to_numpy(dtype=float)
    for name, frame in list(filtered_frames.items())[1:]:
        aligned_actual = shared_keys.merge(
            frame[[*row_keys, "actual"]],
            on=row_keys,
            how="left",
            validate="one_to_one",
        )["actual"].to_numpy(dtype=float)
        if not np.isclose(
            reference_actual,
            aligned_actual,
            rtol=1e-6,
            atol=1e-7,
            equal_nan=True,
        ).all():
            raise ValueError(
                f"Saved {split_name} actual values differ for model '{name}'. "
                "The forecast files cannot be compared fairly."
            )

    # Exclude a row from every model if even one saved forecast is non-finite.
    # This makes all model scores use the same successfully predicted rows.
    shared_scored_keys = shared_keys
    for frame in filtered_frames.values():
        actual = frame["actual"].to_numpy(dtype=float)
        prediction = frame["prediction"].to_numpy(dtype=float)
        finite_rows = frame.loc[
            np.isfinite(actual) & np.isfinite(prediction), row_keys
        ]
        shared_scored_keys = shared_scored_keys.merge(
            finite_rows,
            on=row_keys,
            how="inner",
            validate="one_to_one",
        )
    if shared_scored_keys.empty:
        raise ValueError(
            f"No finite, shared {split_name} predictions are available to score."
        )

    aligned_frames: dict[str, pd.DataFrame] = {}
    summary: list[dict[str, Any]] = []
    for name, frame in frames.items():
        in_common_origins = filtered_frames[name]
        aligned_frames[name] = in_common_origins.merge(
            shared_scored_keys,
            on=row_keys,
            how="inner",
            validate="one_to_one",
        )
        summary.append(
            {
                "model": name,
                "split": split_name,
                "saved_rows": len(frame),
                "rows_in_shared_origins": len(in_common_origins),
                "shared_scored_rows": len(aligned_frames[name]),
                "shared_row_coverage_pct": (
                    100 * len(aligned_frames[name]) / len(in_common_origins)
                    if len(in_common_origins)
                    else 0.0
                ),
            }
        )

    if "fold_origin" in row_keys:
        scored_origins = sorted(
            aligned_frames[reference_name]["fold_origin"].dt.strftime("%Y-%m-%d").unique()
        )
    else:
        scored_origins = []
    return aligned_frames, scored_origins, summary


def _load_optional_json(path: Path, default: Any) -> Any:
    """Read saved run metadata, or return a beginner-friendly default."""
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _aligned_learning_curve(
    folder: Path,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, float] | None]:
    """Select learning curves for scored weeks and align training MAE to them."""
    path = folder / "learning_curve.csv"
    if not path.exists():
        return None, None, None

    curve = pd.read_csv(path)
    needed = {"fold", "iteration", "split", "loss"}
    if not needed.issubset(curve.columns):
        return curve, None, None

    curve["fold"] = pd.to_datetime(curve["fold"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    scored_origins = set(
        pd.to_datetime(validation["fold_origin"]).dt.strftime("%Y-%m-%d")
    )
    selected = curve.loc[curve["fold"].isin(scored_origins)].copy()
    # New tuned runs label untouched folds explicitly. Older runs may not have
    # this phase column; in that case, their matching saved prediction weeks
    # remain useful for a fit diagnostic, with the selection caveat in the report.
    if "phase" in selected.columns and (selected["phase"] == "comparison").any():
        selected = selected.loc[selected["phase"] == "comparison"].copy()
    if selected.empty:
        return curve, selected, None

    selected["iteration"] = pd.to_numeric(selected["iteration"], errors="coerce")
    selected["loss"] = pd.to_numeric(selected["loss"], errors="coerce")
    train_losses: list[float] = []
    aligned_folds: set[str] = set()
    for _, fold_curve in selected.groupby("fold", sort=True):
        split_names = fold_curve["split"].astype(str).str.lower()
        validation_rows = fold_curve.loc[
            split_names.isin({"validation", "valid", "valid_0"})
            & np.isfinite(fold_curve["loss"])
            & np.isfinite(fold_curve["iteration"])
        ]
        training_rows = fold_curve.loc[
            split_names.isin({"training", "train", "train_0"})
            & np.isfinite(fold_curve["loss"])
            & np.isfinite(fold_curve["iteration"])
        ]
        if validation_rows.empty or training_rows.empty:
            continue
        best_row = validation_rows.loc[validation_rows["loss"].idxmin()]
        matching_train = training_rows.loc[
            training_rows["iteration"] == best_row["iteration"], "loss"
        ]
        if len(matching_train) and np.isfinite(matching_train.iloc[0]):
            train_losses.append(float(matching_train.iloc[0]))
            aligned_folds.add(str(fold_curve["fold"].iloc[0]))

    if not train_losses or aligned_folds != scored_origins:
        return curve, selected, None
    return curve, selected, {"mae": float(np.mean(train_losses))}


def _reevaluate_saved_models(metrics_dir: Path) -> int:
    """Regenerate reports from saved predictions without fitting any models."""
    if not metrics_dir.exists():
        raise FileNotFoundError(f"Metrics directory does not exist: {metrics_dir}")

    validation_frames: dict[str, pd.DataFrame] = {}
    holdout_frames: dict[str, pd.DataFrame] = {}
    for folder in sorted(path for path in metrics_dir.iterdir() if path.is_dir()):
        validation_path = folder / "validation_predictions.csv"
        holdout_path = folder / "holdout_predictions.csv"
        if validation_path.exists() and holdout_path.exists():
            validation_frames[folder.name] = _read_saved_predictions(
                validation_path, ROW_KEYS, "validation"
            )
            holdout_frames[folder.name] = _read_saved_predictions(
                holdout_path, ["city_id", "store_id", "product_id", "dt"], "held-out"
            )

    if not validation_frames:
        raise FileNotFoundError(
            f"No trained models with both saved prediction files were found in {metrics_dir}."
        )

    validation_aligned, origins, validation_summary = _align_saved_predictions(
        validation_frames, ROW_KEYS, "rolling validation"
    )
    holdout_aligned, _, holdout_summary = _align_saved_predictions(
        holdout_frames,
        ["city_id", "store_id", "product_id", "dt"],
        "held-out evaluation",
    )
    pd.DataFrame(validation_summary + holdout_summary).to_csv(
        metrics_dir / "reevaluation_summary.csv", index=False
    )

    warnings = (
        "These scorecards were regenerated from saved predictions; no model was fitted. "
        "Every included model uses the same intersected target rows and actual values, "
        "and rows with a non-finite prediction from any model were excluded for all models. "
        "The original prediction CSV files were preserved; aligned rows are saved as "
        "`comparison_validation_predictions.csv` and `comparison_holdout_predictions.csv`. "
        "Row alignment makes the error metrics directly comparable, but it cannot undo "
        "hyperparameter selection that used these same historical validation weeks. "
        "For a fresh untouched rolling comparison, run `pipeline train all --retrain --folds 5`."
    )
    validation_dates = ", ".join(origins) if origins else "not applicable"
    reevaluation_note = f"{warnings} Shared rolling origins scored: {validation_dates}."

    for model_name in validation_aligned:
        folder = metrics_dir / model_name
        note_data = _load_optional_json(folder / "run_notes.json", [])
        if isinstance(note_data, list):
            notes = [str(item) for item in note_data]
        else:
            notes = [str(note_data)]
        parameters = _load_optional_json(folder / "parameters.json", {})
        tuning_path = folder / "hyperparameter_search.csv"
        feature_path = folder / "feature_importance.csv"
        tuning = pd.read_csv(tuning_path) if tuning_path.exists() else None
        feature_importance = pd.read_csv(feature_path) if feature_path.exists() else None
        learning_curve, diagnostic_curve, aligned_train_metrics = _aligned_learning_curve(
            folder, validation_aligned[model_name]
        )
        scores = write_model_report(
            model_name,
            validation_aligned[model_name],
            holdout_aligned[model_name],
            notes,
            output_root=metrics_dir,
            train_metrics=aligned_train_metrics,
            parameters=parameters if isinstance(parameters, dict) else {},
            tuning_results=tuning,
            feature_importance=feature_importance,
            learning_curve=learning_curve,
            diagnostic_learning_curve=(
                diagnostic_curve if diagnostic_curve is not None else pd.DataFrame()
            ),
            comparison_note=reevaluation_note,
            save_prediction_files=False,
            baseline_candidates={
                name: validation_aligned[name]
                for name in BASELINE_NAMES
                if name in validation_aligned
            },
        )
        print(
            f"Reevaluated {model_name}: validation MAE="
            f"{scores['validation']['mae']:.4f}, "
            f"held-out MAE={scores['holdout']['mae']:.4f}"
        )

    print(f"Shared rolling origins: {validation_dates}")
    print(f"Row coverage details: {metrics_dir / 'reevaluation_summary.csv'}")
    print("Saved forecasts were reused; no training or tuning was run.")
    return 0


def _prepare_lstm_history(data_dir: Path, panel: RetailPanel) -> LSTMHourlyHistory:
    """Build or reuse the processed, historical-only hourly feature cache."""
    return load_lstm_hourly_history(
        data_dir / "train.parquet",
        panel,
        data_dir.parent / "processed",
    )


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
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    fits: list[FoldFit] = []
    for origin in tqdm(scoring_origins, desc="Training LightGBM folds", unit="fold"):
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
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        train_metrics=train_metrics,
        parameters=final_parameters,
        feature_importance=_feature_importance(fits),
        learning_curve=_learning_curve_frame(fits, scoring_origins),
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
    """Select settings on intermediate weeks, then score them on untouched weeks."""
    if len(origins) < 5:
        raise ValueError(
            "LightGBM tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks."
        )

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

    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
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
    selection_origins = _selection_origins(origins)
    search_results["selection_rule"] = (
        "search on first week; choose among top settings and exact defaults on "
        "intermediate weeks; score selected settings on the last two untouched weeks"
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
            f"Selected settings from the top candidates and untuned defaults on {[origin.date().isoformat() for origin in selection_origins]}.",
            f"The scorecard uses later untouched comparison weeks: {[origin.date().isoformat() for origin in scoring_origins]}.",
            "The candidate-selection weeks do not appear in the headline validation score, which keeps the tuning result from being evaluated on weeks used to choose the settings.",
            f"Selected settings: {json.dumps(selected_parameters, sort_keys=True)}",
            f"Confirmation fits use at most {max_train_rows:,} sampled rows; search fits use at most {tune_max_train_rows:,} rows.",
            "The held-out evaluation file was not used to select or confirm settings.",
            f"Later-fold best iterations: {selected_iterations}; final fit uses their median ({final_parameters['n_estimators']}).",
            f"Final fitted artifact and category schema: {artifact}",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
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


def _save_mlp_artifact(
    name: str,
    model: Any,
    preprocessor: Any,
    parameters: dict[str, Any],
    *,
    epochs: int,
    seed: int,
) -> Path:
    """Save network weights and their exact preprocessing recipe together."""
    import torch

    output = Path("saved_models")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.pt"
    checkpoint = {
        "format_version": 1,
        "model_name": name,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "parameters": parameters,
        "preprocessor": preprocessor.to_dict(),
        "epochs": int(epochs),
        "seed": int(seed),
    }
    torch.save(checkpoint, path)
    return path


def _mlp_curve(fits: list[MLPFoldFit]) -> pd.DataFrame:
    """Combine the epoch-by-epoch losses recorded from validation folds."""
    curves = [fit.learning_curve for fit in fits if not fit.learning_curve.empty]
    return pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()


def _run_mlp(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    max_train_rows: int,
    max_epochs: int,
    patience: int,
    seed: int,
    model_name: str = "mlp",
) -> None:
    """Fit the standard MLP on rolling weeks and score the held-out week."""
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    fits: list[MLPFoldFit] = []
    for origin in tqdm(scoring_origins, desc=f"Training {model_name} folds", unit="fold"):
        fits.append(
            fit_mlp_validation_fold(
                panel,
                origin,
                MLP_DEFAULT_PARAMETERS,
                max_train_rows=max_train_rows,
                max_epochs=max_epochs,
                patience=patience,
                # Match LightGBM's fold sampling seed for a fair comparison.
                random_state=seed,
                model_name=model_name,
                show_progress=True,
            )
        )

    validation = pd.concat(
        [fit.predictions for fit in fits], ignore_index=True
    )
    selected_epochs = [fit.best_epoch for fit in fits]
    final_epochs = max(1, int(statistics.median(selected_epochs)))
    final_model, preprocessor, holdout, _ = fit_final_mlp(
        panel,
        evaluation,
        MLP_DEFAULT_PARAMETERS,
        epochs=final_epochs,
        max_train_rows=max_train_rows,
        random_state=seed,
        model_name=model_name,
        show_progress=True,
    )
    artifact = _save_mlp_artifact(
        model_name,
        final_model,
        preprocessor,
        MLP_DEFAULT_PARAMETERS,
        epochs=final_epochs,
        seed=seed,
    )
    train_metrics = {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
    metrics = write_model_report(
        model_name,
        validation,
        holdout,
        notes=[
            "The MLP uses the same safe calendar, exact-date lag, recent-week, and historical stockout features as LightGBM.",
            "City, store, product, management, and category IDs use learned embeddings rather than numeric distances or one-hot columns.",
            "Each rolling fold fits its own ID vocabulary, median imputation, robust numeric scaling, and target scaling on training data only.",
            "Missing historical features remain visible through both median-filled values and missing-value indicator columns.",
            f"Each fold uses at most {max_train_rows:,} sampled rows; the final fit uses {final_epochs} epochs, the median best epoch across folds.",
            "The nested hourly arrays are excluded because the engineered daily history is the selected feature set and target-day hourly sales would leak the answer.",
            f"Final PyTorch model and preprocessing state: {artifact}",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        train_metrics=train_metrics,
        parameters=MLP_DEFAULT_PARAMETERS,
        learning_curve=_mlp_curve(fits),
    )
    print(
        f"{model_name}: rolling MAE={metrics['validation']['mae']:.4f}, "
        f"WAPE={metrics['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={metrics['holdout']['wape_pct']:.2f}%"
    )


def _run_tuned_mlp(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    number_of_trials: int,
    max_train_rows: int,
    search_max_train_rows: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> None:
    """Tune an MLP, select finalists, then score untouched weeks and the holdout."""
    if len(origins) < 5:
        raise ValueError(
            "MLP tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks. "
            "Use --folds 5 or more."
        )

    trial_bar = tqdm(
        total=number_of_trials,
        desc="Searching MLP settings",
        unit="trial",
    )
    confirmation_bar = tqdm(
        desc="Confirming MLP settings",
        unit="fit",
    )

    def update_search(trial: int, total: int, row: dict[str, Any]) -> None:
        trial_bar.set_postfix(
            val_mae=f"{row['search_mae']:.3f}",
            best_epoch=row["search_best_epoch"],
            default=row["is_default"],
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
        selected_parameters, search_results, learning_curve, fits = (
            tune_mlp_on_rolling_folds(
                panel,
                origins,
                number_of_trials,
                max_train_rows=max_train_rows,
                search_max_train_rows=search_max_train_rows,
                max_epochs=max_epochs,
                patience=patience,
                seed=seed,
                search_progress_callback=update_search,
                confirmation_progress_callback=update_confirmation,
            )
        )
    finally:
        trial_bar.close()
        confirmation_bar.close()

    validation = pd.concat(
        [fit.predictions for fit in fits], ignore_index=True
    )
    validation["model"] = "mlp_tuned"
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    selected_epochs = [fit.best_epoch for fit in fits]
    final_epochs = max(1, int(statistics.median(selected_epochs)))
    final_model, preprocessor, holdout, _ = fit_final_mlp(
        panel,
        evaluation,
        selected_parameters,
        epochs=final_epochs,
        max_train_rows=max_train_rows,
        random_state=seed,
        model_name="mlp_tuned",
        show_progress=True,
    )
    artifact = _save_mlp_artifact(
        "mlp_tuned",
        final_model,
        preprocessor,
        selected_parameters,
        epochs=final_epochs,
        seed=seed,
    )

    search_results["selection_rule"] = (
        "search on the first fold; select among top settings and standard MLP on "
        "intermediate folds; score selected settings on the last two untouched folds"
    )
    selected_trial = search_results.iloc[0]
    selected_label = (
        "standard MLP settings" if bool(selected_trial["is_default"]) else "tuned settings"
    )
    train_metrics = {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
    metrics = write_model_report(
        "mlp_tuned",
        validation,
        holdout,
        notes=[
            f"Searched {number_of_trials} configurations, including the exact standard MLP, on {origins[0].date()}.",
            f"Selected settings against the standard MLP on {[origin.date().isoformat() for origin in _selection_origins(origins)]}.",
            f"The main validation score uses later untouched weeks: {[origin.date().isoformat() for origin in scoring_origins]}.",
            "The selected settings can score better or worse than the standard MLP on these untouched weeks; that is the independent comparison.",
            f"Search fits use at most {search_max_train_rows:,} rows; selection, comparison, and final fits use at most {max_train_rows:,} rows.",
            f"Selected settings: {json.dumps(selected_parameters, sort_keys=True)}",
            f"Untouched comparison-fold best epochs: {selected_epochs}; final model uses their median ({final_epochs}).",
            "All feature encoding and scaling is fitted within each training fold. eval.parquet is used only for the final score.",
            f"Final PyTorch model and preprocessing state: {artifact}",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        train_metrics=train_metrics,
        parameters=selected_parameters,
        tuning_results=search_results,
        learning_curve=learning_curve,
    )
    print(
        f"MLP tuning selected {selected_label}: confirmation MAE="
        f"{selected_trial['confirmation_mae']:.4f}"
    )
    print(
        f"mlp_tuned: later-fold MAE={metrics['validation']['mae']:.4f}, "
        f"WAPE={metrics['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={metrics['holdout']['wape_pct']:.2f}%"
    )


def _lstm_coverage_note(validation: pd.DataFrame, sequence_length: int) -> str:
    """Explain how much historical context the LSTM could see on validation."""
    daily_mean = float(validation["observed_daily_history_days"].mean())
    daily_full = float(
        100
        * (validation["observed_daily_history_days"] == sequence_length).mean()
    )
    hourly_mean = float(validation["observed_hourly_profile_days"].mean())
    return (
        f"Validation history coverage: {daily_mean:.1f} of {sequence_length} daily "
        f"dates observed on average ({daily_full:.1f}% had a complete daily window); "
        f"{hourly_mean:.1f} of 7 hourly profiles observed on average."
    )


def _run_lstm(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    max_train_rows: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> None:
    """Train the standard LSTM on rolling folds and score the held-out week."""
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    validation_parts: list[pd.DataFrame] = []
    train_maes: list[float] = []
    train_rmses: list[float] = []
    best_epochs: list[int] = []
    learning_curves: list[pd.DataFrame] = []

    for origin in tqdm(scoring_origins, desc="Training LSTM folds", unit="fold"):
        fit = fit_lstm_validation_fold(
            panel,
            history,
            origin,
            LSTM_DEFAULT_PARAMETERS,
            max_train_rows=max_train_rows,
            max_epochs=max_epochs,
            patience=patience,
            random_state=seed,
            model_name="lstm",
            show_progress=True,
        )
        validation_parts.append(fit.predictions)
        train_maes.append(fit.train_mae)
        train_rmses.append(fit.train_rmse)
        best_epochs.append(fit.best_epoch)
        learning_curves.append(fit.learning_curve)
        # This run only needs fold predictions and scores; release GPU weights.
        del fit

    validation = pd.concat(validation_parts, ignore_index=True)
    final_epochs = max(1, int(statistics.median(best_epochs)))
    final_model, preprocessor, holdout, _ = fit_final_lstm(
        panel,
        history,
        evaluation,
        LSTM_DEFAULT_PARAMETERS,
        epochs=final_epochs,
        max_train_rows=max_train_rows,
        random_state=seed,
        model_name="lstm",
        show_progress=True,
    )
    artifact = save_lstm_artifact(
        "lstm",
        final_model,
        preprocessor,
        LSTM_DEFAULT_PARAMETERS,
        epochs=final_epochs,
        seed=seed,
        hourly_cache_path=history.cache_path,
    )
    train_metrics = {
        "mae": float(np.mean(train_maes)),
        "rmse": float(np.mean(train_rmses)),
    }
    curves = [curve for curve in learning_curves if not curve.empty]
    learning_curve = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    scores = write_model_report(
        "lstm",
        validation,
        holdout,
        notes=[
            "The LSTM predicts the same daily normalized-sales target and seven-day forecast rows as LightGBM.",
            "It combines the existing safe calendar, lag, stockout, and identifier features with a 28-day daily history sequence.",
            "Historical 24-hour arrays are summarized into six four-hour sales shares and six stock-status rates. Only days on or before each forecast origin are used; missing dates carry a separate observed-row flag.",
            "The hourly cache is stored in datasets/processed and contains only derived historical features.",
            "Hourly stock-status patterns describe recorded availability; the model does not treat them as proof of lost demand or use them to change sales values.",
            _lstm_coverage_note(validation, int(LSTM_DEFAULT_PARAMETERS["sequence_length"])),
            f"Rolling-fold best epochs were {best_epochs}; the final model uses their median ({final_epochs}).",
            f"Each fit uses at most {max_train_rows:,} sampled training rows (0 means all eligible rows).",
            f"Final PyTorch checkpoint and preprocessing state: {artifact}",
            "The held-out evaluation file is scored after settings are fixed; its hourly arrays are not model inputs.",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        train_metrics=train_metrics,
        parameters=LSTM_DEFAULT_PARAMETERS,
        learning_curve=learning_curve,
    )
    print(
        f"lstm: rolling MAE={scores['validation']['mae']:.4f}, "
        f"WAPE={scores['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={scores['holdout']['wape_pct']:.2f}%"
    )


def _run_tuned_lstm(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    *,
    number_of_trials: int,
    max_train_rows: int,
    search_max_train_rows: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> None:
    """Tune LSTM settings with Optuna, confirm them, and score held-out data."""
    if len(origins) < 5:
        raise ValueError(
            "LSTM tuning needs at least five rolling folds: one search week, "
            "two candidate-selection weeks, and two untouched comparison weeks. "
            "Use --folds 5 or more."
        )

    trial_bar = tqdm(
        total=number_of_trials,
        desc="Searching LSTM settings",
        unit="trial",
    )
    confirmation_bar = tqdm(desc="Confirming LSTM settings", unit="fit")

    def update_search(trial: int, total: int, row: dict[str, Any]) -> None:
        trial_bar.set_postfix(
            val_mae=f"{row['search_mae']:.3f}",
            best_epoch=row["search_best_epoch"],
            default=row["is_default"],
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
        selected_parameters, search_results, learning_curve, fits = (
            tune_lstm_on_rolling_folds(
                panel,
                history,
                origins,
                number_of_trials,
                max_train_rows=max_train_rows,
                search_max_train_rows=search_max_train_rows,
                max_epochs=max_epochs,
                patience=patience,
                seed=seed,
                search_progress_callback=update_search,
                confirmation_progress_callback=update_confirmation,
            )
        )
    finally:
        trial_bar.close()
        confirmation_bar.close()

    validation = pd.concat(
        [fit.predictions for fit in fits], ignore_index=True
    )
    validation["model"] = "lstm_tuned"
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    selected_epochs = [fit.best_epoch for fit in fits]
    final_epochs = max(1, int(statistics.median(selected_epochs)))
    final_model, preprocessor, holdout, _ = fit_final_lstm(
        panel,
        history,
        evaluation,
        selected_parameters,
        epochs=final_epochs,
        max_train_rows=max_train_rows,
        random_state=seed,
        model_name="lstm_tuned",
        show_progress=True,
    )
    artifact = save_lstm_artifact(
        "lstm_tuned",
        final_model,
        preprocessor,
        selected_parameters,
        epochs=final_epochs,
        seed=seed,
        hourly_cache_path=history.cache_path,
    )

    search_results["selection_rule"] = (
        "search first rolling week with Optuna TPE; select among top settings "
        "and standard LSTM on intermediate weeks; score selected settings on "
        "the last two untouched weeks"
    )
    selected_trial = search_results.iloc[0]
    selected_label = (
        "standard LSTM settings"
        if bool(selected_trial["is_default"])
        else "tuned settings"
    )
    selection_dates = [
        origin.date().isoformat() for origin in _selection_origins(origins)
    ]
    comparison_dates = [origin.date().isoformat() for origin in scoring_origins]
    standard_trial = search_results.loc[search_results["is_default"]].iloc[0]
    matched_week_note = (
        f"Candidate selection used the intermediate weeks {selection_dates}: "
        f"selected settings MAE={selected_trial['confirmation_mae']:.4f}, "
        f"WAPE={selected_trial['confirmation_wape_pct']:.2f}%; standard LSTM "
        f"MAE={standard_trial['confirmation_mae']:.4f}, "
        f"WAPE={standard_trial['confirmation_wape_pct']:.2f}%. The headline "
        f"validation score is from the separate untouched weeks {comparison_dates}."
    )
    train_metrics = {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
    scores = write_model_report(
        "lstm_tuned",
        validation,
        holdout,
        notes=[
            f"Optuna TPE searched {number_of_trials} configurations, including standard LSTM settings, on {origins[0].date()}.",
            f"Top settings and the standard LSTM were compared on the intermediate selection weeks {selection_dates}.",
            f"The headline validation score uses the later untouched weeks {comparison_dates}; eval.parquet was not used to choose settings.",
            matched_week_note,
            "The selection-week winner can still perform better or worse than the standard LSTM on the untouched validation weeks; those scores are the fair comparison.",
            f"Search fits use at most {search_max_train_rows:,} rows; confirmation and final fits use at most {max_train_rows:,} rows.",
            f"Selected settings: {json.dumps(selected_parameters, sort_keys=True)}",
            _lstm_coverage_note(validation, int(selected_parameters["sequence_length"])),
            f"Untouched comparison-fold best epochs were {selected_epochs}; the final model uses their median ({final_epochs}).",
            "The model uses the same safe daily features as LightGBM plus gap-aware daily history and historical four-hour summaries from the nested columns.",
            "Hourly stock-status patterns are predictive context only; they do not establish that stockouts caused sales changes.",
            f"Final PyTorch checkpoint and preprocessing state: {artifact}",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        train_metrics=train_metrics,
        parameters=selected_parameters,
        tuning_results=search_results,
        learning_curve=learning_curve,
    )
    print(
        f"LSTM tuning selected {selected_label}: confirmed MAE="
        f"{selected_trial['confirmation_mae']:.4f}"
    )
    print(
        f"lstm_tuned: later-fold MAE={scores['validation']['mae']:.4f}, "
        f"WAPE={scores['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={scores['holdout']['wape_pct']:.2f}%"
    )


def _run_timesfm3(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    metrics_dir: Path,
    data_dir: Path,
    *,
    batch_size: int,
    device: str | None,
) -> None:
    """Evaluate frozen TimesFM3 on the same rolling and held-out rows."""
    checkpoint_dir = Path("saved_models") / "timesfm3"
    scoring_origins = _comparison_origins(origins)
    expected_validation = _expected_validation_rows(panel, scoring_origins)
    # Reuse the already validated, training-only summary of nested hourly data.
    # This creates or reuses datasets/processed/lstm_hourly_features_train.npy;
    # evaluation-week hourly arrays are never read as model inputs.
    hourly_history = _prepare_lstm_history(data_dir, panel)
    validation, holdout, parameters = evaluate_timesfm3(
        panel,
        evaluation,
        origins,
        checkpoint_dir,
        hourly_history,
        batch_size=batch_size,
        device=device,
    )
    parameters["rolling_validation_origins"] = [
        origin.date().isoformat() for origin in scoring_origins
    ]
    cold_start_rows = int(
        (validation["prediction_source"] != "timesfm3").sum()
    )
    holdout_cold_start_rows = int(
        (holdout["prediction_source"] != "timesfm3").sum()
    )

    metrics = write_model_report(
        "timesfm3",
        validation,
        holdout,
        notes=[
            "TimesFM 3.0 is used in frozen, zero-shot mode; no RetailIQ training or tuning is performed.",
            "Each city-store-product series is forecast independently because the source panel is sparse and the model's numeric covariates cannot meaningfully encode arbitrary store and product IDs.",
            "Input context is the daily sales history through the forecast origin. Missing dates stay unknown; TimesFM3 internally interpolates gaps, and an observed-date indicator is supplied as a past-only covariate.",
            "Past stockout fraction and the validated six four-hour sales shares plus six stock-status rates are past-only covariates. Weekday and annual-cycle values are known calendar covariates for both context and forecast dates.",
            f"Nested hourly values were summarized from training rows and cached at {hourly_history.cache_path}; the preprocessing checks that hourly sales sum to daily sales and hourly stock flags match the recorded stockout count.",
            f"Forecasts without any history at the origin use the training-only global median ({cold_start_rows:,} validation rows; {holdout_cold_start_rows:,} held-out rows).",
            "The point prediction is TimesFM3's median quantile, constrained to nonnegative values. q10 and q90 are saved in prediction files as an 80% forecast interval; interval calibration is not included in the shared point-metric scorecard.",
            "The locally downloaded TimesFM 3.0 checkpoint weights are licensed for non-commercial, non-production use only.",
        ],
        output_root=metrics_dir,
        expected_validation=expected_validation,
        expected_holdout=evaluation,
        parameters=parameters,
        fit_assessment_note=(
            "TimesFM3 is a frozen pretrained model used without RetailIQ fine-tuning. "
            "Overfitting to this project's training rows does not apply; this run has "
            "no project-specific training loss curve."
        ),
    )
    print(
        f"timesfm3: rolling MAE={metrics['validation']['mae']:.4f}, "
        f"WAPE={metrics['validation']['wape_pct']:.2f}%; "
        f"held-out WAPE={metrics['holdout']['wape_pct']:.2f}%"
    )


def _trial_count(args: argparse.Namespace, model_name: str) -> int:
    """Keep a reasonable trial budget for each search command."""
    if args.trials is not None:
        return int(args.trials)
    return {"lightgbm": 30, "mlp": 20, "lstm": 24}[model_name]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Train and evaluate RetailIQ seven-day sales forecasting models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a model or score a baseline.")
    train.add_argument("model", help="Model name; use `pipeline models` to list candidates.")
    train.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Total rolling weeks; tuning uses search and selection weeks before the last two shared scoring weeks (default: 5).",
    )
    train.add_argument("--max-train-rows", type=int, default=1_000_000, help="Rows per LightGBM fit; use 0 for all rows.")
    train.add_argument("--tune-max-train-rows", type=int, default=1_000_000, help="Rows per tuning trial (default: 1,000,000).")
    train.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Trials: LightGBM random 30; MLP Optuna 20; LSTM Optuna 24 by default.",
    )
    train.add_argument("--mlp-max-train-rows", type=int, default=1_000_000, help="Training examples per MLP fit; use 0 for all eligible rows.")
    train.add_argument("--mlp-search-rows", type=int, default=150_000, help="Training examples per initial MLP search trial.")
    train.add_argument("--mlp-epochs", type=int, default=40, help="Maximum MLP epochs before early stopping.")
    train.add_argument("--mlp-patience", type=int, default=7, help="MLP epochs to wait for validation improvement.")
    train.add_argument("--lstm-max-train-rows", type=int, default=1_000_000, help="Training examples per LSTM fit; use 0 for all eligible rows.")
    train.add_argument("--lstm-search-rows", type=int, default=100_000, help="Training examples per initial LSTM tuning trial.")
    train.add_argument("--lstm-epochs", type=int, default=35, help="Maximum LSTM epochs before early stopping.")
    train.add_argument("--lstm-patience", type=int, default=8, help="LSTM epochs to wait for validation improvement.")
    train.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    train.add_argument("--retrain", action="store_true", help="Train again even when saved results already exist.")
    train.add_argument(
        "--reevaluate",
        action="store_true",
        help="Regenerate reports for all saved models from their predictions, without training (use with `train all`).",
    )
    train.add_argument(
        "--timesfm-batch-size",
        type=int,
        default=4,
        help="TimesFM3 series per inference batch (default: 4; increase only if memory allows).",
    )
    train.add_argument(
        "--timesfm-device",
        choices=("cpu", "cuda"),
        default=None,
        help="TimesFM3 inference device; by default the library uses CUDA when available, otherwise CPU.",
    )
    train.add_argument("--data-dir", type=Path, default=Path("datasets/raw"))
    train.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate a pretrained model without fine-tuning it."
    )
    evaluate.add_argument("model", help="Implemented pretrained model: timesfm3.")
    evaluate.add_argument("--folds", type=int, default=5)
    evaluate.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="TimesFM3 series per inference batch (default: 4).",
    )
    evaluate.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Inference device; default is CUDA when available, otherwise CPU.",
    )
    evaluate.add_argument("--data-dir", type=Path, default=Path("datasets/raw"))
    evaluate.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    tune = subparsers.add_parser("tune", help="Tune an implemented model on rolling validation data.")
    tune.add_argument("model", help="Currently implemented tuners: lightgbm, mlp, and lstm.")
    tune.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Total rolling weeks: search and selection weeks plus two untouched scoring weeks (default: 5).",
    )
    tune.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Trials: LightGBM random 30; MLP Optuna 20; LSTM Optuna 24 by default.",
    )
    tune.add_argument("--mlp-max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--mlp-search-rows", type=int, default=150_000)
    tune.add_argument("--mlp-epochs", type=int, default=40)
    tune.add_argument("--mlp-patience", type=int, default=7)
    tune.add_argument("--lstm-max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--lstm-search-rows", type=int, default=100_000)
    tune.add_argument("--lstm-epochs", type=int, default=35)
    tune.add_argument("--lstm-patience", type=int, default=8)
    tune.add_argument("--max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--tune-max-train-rows", type=int, default=1_000_000)
    tune.add_argument("--seed", type=int, default=42)
    tune.add_argument("--retrain", action="store_true", help="Tune and train again even when saved results already exist.")
    tune.add_argument("--data-dir", type=Path, default=Path("datasets/raw"))
    tune.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    compare = subparsers.add_parser(
        "compare", help="Compare saved model forecasts and generate metrics and charts."
    )
    compare.add_argument("--metrics-dir", type=Path, default=Path("metrics"))

    subparsers.add_parser("models", help="List planned model commands and implementation status.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse a command and run the corresponding experiment."""
    args = _parser().parse_args(argv)
    if args.command == "models":
        implemented = {
            "baselines",
            "lightgbm",
            "lightgbm_tuned",
            "mlp",
            "mlp_tuned",
            "lstm",
            "lstm_tuned",
            "timesfm3",
        }
        for name in PLANNED_MODELS:
            status = "Implemented" if name in implemented else "Not implemented yet"
            if name == "lightgbm_tuned":
                status += " (run `pipeline tune lightgbm`)"
            if name == "mlp_tuned":
                status += " (run `pipeline tune mlp`)"
            if name == "lstm_tuned":
                status += " (run `pipeline tune lstm`)"
            if name == "timesfm3":
                status += " (run `pipeline evaluate timesfm3`; pretrained zero-shot model)"
            print(f"{name}: {status}")
        return 0

    if args.command == "compare":
        try:
            outputs = generate_model_comparison(args.metrics_dir)
        except (FileNotFoundError, ValueError) as error:
            print(f"Could not compare saved models: {error}")
            return 2
        print(f"Model comparison: {outputs['report']}")
        print(f"Metric table: {outputs['metrics']}")
        print(f"Metric leaders: {outputs['metric_leaders']}")
        print(f"Validation chart: {outputs['validation_chart']}")
        print(f"Held-out chart: {outputs['holdout_chart']}")
        print(f"Forecast-horizon chart: {outputs['horizon_chart']}")
        return 0

    if args.command == "evaluate":
        if args.model != "timesfm3":
            print("Currently implemented pretrained evaluation: timesfm3.")
            return 2
        evaluation, panel = load_run_data(args.data_dir)
        origins = get_validation_origins(panel.frame, evaluation, args.folds)
        print("Rolling validation origins:", ", ".join(day.date().isoformat() for day in origins))
        _ensure_baselines(panel, evaluation, origins, args.metrics_dir, retrain=False)
        _run_timesfm3(
            panel,
            evaluation,
            origins,
            args.metrics_dir,
            args.data_dir,
            batch_size=args.batch_size,
            device=args.device,
        )
        return 0

    if args.command == "train" and args.model not in PLANNED_MODELS and args.model != "all":
        print(f"Unknown model: {args.model}. Run `pipeline models` to list planned models.")
        return 2
    if args.command == "tune" and args.model == "timesfm3":
        print("TimesFM3 uses frozen pretrained weights and has no tuning workflow.")
        return 0
    if args.command == "tune" and args.model not in ("lightgbm", "mlp", "lstm"):
        if args.model in PLANNED_MODELS:
            print(f"Tuning {args.model}: Not implemented yet")
            return 0
        print(f"Unknown model: {args.model}. Run `pipeline models` to list planned models.")
        return 2

    if args.command == "train" and args.model not in (
        "baselines", "lightgbm", "lightgbm_tuned", "mlp", "mlp_tuned",
        "lstm", "lstm_tuned", "timesfm3", "all"
    ):
        print(f"Training {args.model}: Not implemented yet")
        return 0

    if args.command == "train" and getattr(args, "reevaluate", False):
        if args.model != "all":
            print("Use `pipeline train all --reevaluate` to refresh every saved model report.")
            return 2
        if args.retrain:
            print("Use either --reevaluate or --retrain; reevaluation does not train models.")
            return 2
        try:
            return _reevaluate_saved_models(args.metrics_dir)
        except (FileNotFoundError, ValueError) as error:
            print(f"Could not reevaluate saved models: {error}")
            return 2

    # Avoid even loading the large training dataset when every requested model
    # already has its checkpoint and saved evaluation outputs.
    if (
        args.command == "train"
        and args.model == "all"
        and not args.retrain
        and _all_models_already_trained(args.metrics_dir)
    ):
        print("All models are already trained and evaluated; nothing to retrain.")
        print("Use --retrain to fit or evaluate them again.")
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
        if args.model in ("mlp", "mlp_tuned") and _already_trained(
            args.model, args.metrics_dir
        ):
            print(f"Already trained: {args.model}")
            return 0
        if args.model in ("lstm", "lstm_tuned") and _already_trained(
            args.model, args.metrics_dir
        ):
            print(f"Already trained: {args.model}")
            return 0
        if args.model == "timesfm3" and _already_trained(
            args.model, args.metrics_dir
        ):
            print("Already evaluated: timesfm3")
            return 0
    if args.command == "tune" and not args.retrain:
        tuned_name = {
            "lightgbm": "lightgbm_tuned",
            "mlp": "mlp_tuned",
            "lstm": "lstm_tuned",
        }[args.model]
        if _already_trained(tuned_name, args.metrics_dir):
            print(f"Already trained: {tuned_name}")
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
                number_of_trials=_trial_count(args, "lightgbm"),
                max_train_rows=args.max_train_rows,
                tune_max_train_rows=args.tune_max_train_rows,
                seed=args.seed,
            )
        if args.model == "mlp":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            _run_mlp(
                panel,
                evaluation,
                origins,
                metrics_dir,
                max_train_rows=args.mlp_max_train_rows,
                max_epochs=args.mlp_epochs,
                patience=args.mlp_patience,
                seed=args.seed,
            )
        if args.model == "mlp_tuned":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            _run_tuned_mlp(
                panel,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=_trial_count(args, "mlp"),
                max_train_rows=args.mlp_max_train_rows,
                search_max_train_rows=args.mlp_search_rows,
                max_epochs=args.mlp_epochs,
                patience=args.mlp_patience,
                seed=args.seed,
            )
        if args.model == "lstm":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            hourly_history = _prepare_lstm_history(data_dir, panel)
            _run_lstm(
                panel,
                hourly_history,
                evaluation,
                origins,
                metrics_dir,
                max_train_rows=args.lstm_max_train_rows,
                max_epochs=args.lstm_epochs,
                patience=args.lstm_patience,
                seed=args.seed,
            )
        if args.model == "lstm_tuned":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            hourly_history = _prepare_lstm_history(data_dir, panel)
            _run_tuned_lstm(
                panel,
                hourly_history,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=_trial_count(args, "lstm"),
                max_train_rows=args.lstm_max_train_rows,
                search_max_train_rows=args.lstm_search_rows,
                max_epochs=args.lstm_epochs,
                patience=args.lstm_patience,
                seed=args.seed,
            )
        if args.model == "timesfm3":
            _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
            _run_timesfm3(
                panel,
                evaluation,
                origins,
                metrics_dir,
                data_dir,
                batch_size=args.timesfm_batch_size,
                device=args.timesfm_device,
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
                    number_of_trials=_trial_count(args, "lightgbm"),
                    max_train_rows=args.max_train_rows,
                    tune_max_train_rows=args.tune_max_train_rows,
                    seed=args.seed,
                )
            else:
                print("Already trained: lightgbm_tuned")

            if args.retrain or not _already_trained("mlp", metrics_dir):
                _run_mlp(
                    panel,
                    evaluation,
                    origins,
                    metrics_dir,
                    max_train_rows=args.mlp_max_train_rows,
                    max_epochs=args.mlp_epochs,
                    patience=args.mlp_patience,
                    seed=args.seed,
                )
            else:
                print("Already trained: mlp")

            if args.retrain or not _already_trained("mlp_tuned", metrics_dir):
                _run_tuned_mlp(
                    panel,
                    evaluation,
                    origins,
                    metrics_dir,
                    number_of_trials=_trial_count(args, "mlp"),
                    max_train_rows=args.mlp_max_train_rows,
                    search_max_train_rows=args.mlp_search_rows,
                    max_epochs=args.mlp_epochs,
                    patience=args.mlp_patience,
                    seed=args.seed,
                )
            else:
                print("Already trained: mlp_tuned")

            needs_lstm_work = args.retrain or not (
                _already_trained("lstm", metrics_dir)
                and _already_trained("lstm_tuned", metrics_dir)
            )
            if needs_lstm_work:
                hourly_history = _prepare_lstm_history(data_dir, panel)
                if args.retrain or not _already_trained("lstm", metrics_dir):
                    _run_lstm(
                        panel,
                        hourly_history,
                        evaluation,
                        origins,
                        metrics_dir,
                        max_train_rows=args.lstm_max_train_rows,
                        max_epochs=args.lstm_epochs,
                        patience=args.lstm_patience,
                        seed=args.seed,
                    )
                else:
                    print("Already trained: lstm")

                if args.retrain or not _already_trained("lstm_tuned", metrics_dir):
                    _run_tuned_lstm(
                        panel,
                        hourly_history,
                        evaluation,
                        origins,
                        metrics_dir,
                        number_of_trials=_trial_count(args, "lstm"),
                        max_train_rows=args.lstm_max_train_rows,
                        search_max_train_rows=args.lstm_search_rows,
                        max_epochs=args.lstm_epochs,
                        patience=args.lstm_patience,
                        seed=args.seed,
                    )
                else:
                    print("Already trained: lstm_tuned")
            else:
                print("Already trained: lstm")
                print("Already trained: lstm_tuned")

            if args.retrain or not _already_trained("timesfm3", metrics_dir):
                _run_timesfm3(
                    panel,
                    evaluation,
                    origins,
                    metrics_dir,
                    data_dir,
                    batch_size=args.timesfm_batch_size,
                    device=args.timesfm_device,
                )
            else:
                print("Already evaluated: timesfm3")

        return 0

    if args.command == "tune":
        _ensure_baselines(panel, evaluation, origins, metrics_dir, retrain=False)
        if args.model == "lightgbm":
            _run_tuned_lightgbm(
                panel,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=_trial_count(args, "lightgbm"),
                max_train_rows=args.max_train_rows,
                tune_max_train_rows=args.tune_max_train_rows,
                seed=args.seed,
            )
        elif args.model == "mlp":
            _run_tuned_mlp(
                panel,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=_trial_count(args, "mlp"),
                max_train_rows=args.mlp_max_train_rows,
                search_max_train_rows=args.mlp_search_rows,
                max_epochs=args.mlp_epochs,
                patience=args.mlp_patience,
                seed=args.seed,
            )
        else:
            hourly_history = _prepare_lstm_history(data_dir, panel)
            _run_tuned_lstm(
                panel,
                hourly_history,
                evaluation,
                origins,
                metrics_dir,
                number_of_trials=_trial_count(args, "lstm"),
                max_train_rows=args.lstm_max_train_rows,
                search_max_train_rows=args.lstm_search_rows,
                max_epochs=args.lstm_epochs,
                patience=args.lstm_patience,
                seed=args.seed,
            )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
