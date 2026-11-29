"""Global LightGBM regressor for seven-day normalized-sales forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data import ID_FEATURES, RetailPanel, SERIES_KEYS, TARGET, rows_for_window
from src.evaluation import calculate_metrics


FEATURE_COLUMNS = [
    *ID_FEATURES,
    "horizon_day",
    "weekday_sin",
    "weekday_cos",
    "year_sin",
    "year_cos",
    "sales_lag_1d",
    "sales_lag_7d",
    "sales_lag_14d",
    "sales_lag_28d",
    "sales_mean_prev_7d",
    "observed_days_prev_7d",
    "stockout_hours_mean_prev_7d",
]

DEFAULT_PARAMETERS: dict[str, Any] = {
    "objective": "regression_l1",
    "n_estimators": 900,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "min_split_gain": 0.0,
    "max_bin": 255,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


@dataclass
class FoldFit:
    """Results from fitting and scoring one chronological validation fold."""

    model: Any
    categories: dict[str, list[int]]
    predictions: pd.DataFrame
    train_mae: float
    train_rmse: float
    best_iteration: int
    feature_importance: pd.DataFrame
    evaluation_history: dict[str, Any]


def _lightgbm():
    """Import LightGBM only for commands that actually train the tree model."""
    try:
        import lightgbm as lgb
    except ImportError as error:
        raise RuntimeError(
            "LightGBM is not installed. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from error
    return lgb


def category_values(panel: RetailPanel, cutoff: pd.Timestamp) -> dict[str, list[int]]:
    """Get valid ID categories from information available by a training cutoff."""
    available = panel.frame.loc[panel.frame["dt"] <= cutoff]
    return {
        column: sorted(int(value) for value in available[column].dropna().unique())
        for column in ID_FEATURES
    }


def to_model_matrix(
    features: pd.DataFrame,
    categories: dict[str, list[int]],
) -> pd.DataFrame:
    """Keep model inputs and tell pandas/LightGBM that IDs are categories."""
    matrix = features[FEATURE_COLUMNS].copy()
    for column in ID_FEATURES:
        matrix[column] = pd.Categorical(matrix[column], categories=categories[column])
    for column in FEATURE_COLUMNS:
        if column not in ID_FEATURES:
            matrix[column] = pd.to_numeric(matrix[column], errors="coerce").astype(np.float32)
    return matrix


def _attach_mase_scale(
    panel: RetailPanel,
    predictions: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """Attach a training-only weekly error scale for each predicted series."""
    row_keys = pd.MultiIndex.from_frame(predictions[SERIES_KEYS])
    series_codes = panel.series_keys.get_indexer(row_keys)
    if (series_codes < 0).any():
        raise ValueError("A forecast row contains a series with no training history.")
    scales = panel.seasonal_naive_scales(origin)
    predictions["mase_scale"] = scales[series_codes]
    return predictions


def _make_estimator(parameters: dict[str, Any]):
    lgb = _lightgbm()
    values = DEFAULT_PARAMETERS.copy()
    values.update(parameters)
    values["objective"] = "regression_l1"
    return lgb.LGBMRegressor(**values)


def fit_validation_fold(
    panel: RetailPanel,
    origin: pd.Timestamp,
    parameters: dict[str, Any] | None = None,
    *,
    max_train_rows: int = 1_000_000,
    random_state: int = 42,
    early_stopping_rounds: int = 70,
    log_period: int = 0,
) -> FoldFit:
    """Fit through an origin, early-stop on its following week, and score it."""
    lgb = _lightgbm()
    train_features, train_target = panel.training_examples(
        cutoff=origin,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    target_rows = rows_for_window(panel.frame, origin)
    valid_features, valid_target = panel.forecast_examples(target_rows, origin)
    categories = category_values(panel, origin)
    x_train = to_model_matrix(train_features, categories)
    x_valid = to_model_matrix(valid_features, categories)

    model = _make_estimator(parameters or {})
    callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
    if log_period > 0:
        callbacks.append(lgb.log_evaluation(period=log_period))
    model.fit(
        x_train,
        train_target,
        # LightGBM 4.7 expects multiple validation datasets as tuples.
        eval_X=(x_train, x_valid),
        eval_y=(train_target, valid_target),
        eval_names=["training", "validation"],
        eval_metric="l1",
        callbacks=callbacks,
    )

    train_prediction = np.maximum(model.predict(x_train), 0)
    train_error = train_prediction - train_target.to_numpy(dtype=float)
    train_mae = float(np.abs(train_error).mean())
    train_rmse = float(np.sqrt(np.mean(train_error**2)))

    prediction = np.maximum(
        model.predict(x_valid, num_iteration=model.best_iteration_ or None), 0
    )
    output = target_rows[["city_id", "store_id", "product_id", "dt", TARGET]].reset_index(drop=True).copy()
    output = output.rename(columns={TARGET: "actual"})
    output["prediction"] = prediction
    output["model"] = "lightgbm"
    output["fold_origin"] = origin.date().isoformat()
    output["horizon_day"] = (output["dt"] - origin).dt.days.astype(np.int8)
    output = _attach_mase_scale(panel, output, origin)

    gains = model.booster_.feature_importance(importance_type="gain")
    importance = pd.DataFrame({"feature": FEATURE_COLUMNS, "gain": gains})
    importance = importance.sort_values("gain", ascending=False).reset_index(drop=True)
    history = model.evals_result_
    return FoldFit(
        model=model,
        categories=categories,
        predictions=output,
        train_mae=train_mae,
        train_rmse=train_rmse,
        best_iteration=int(model.best_iteration_ or model.n_estimators),
        feature_importance=importance,
        evaluation_history=history,
    )


def fit_final_model(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    parameters: dict[str, Any],
    *,
    max_train_rows: int = 1_000_000,
    random_state: int = 42,
) -> tuple[Any, dict[str, list[int]], pd.DataFrame, dict[str, float | int]]:
    """Train on all available training rows and score the untouched eval week."""
    final_origin = panel.end_date
    train_features, train_target = panel.training_examples(
        cutoff=final_origin,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    categories = category_values(panel, final_origin)
    x_train = to_model_matrix(train_features, categories)
    x_holdout, y_holdout = panel.forecast_examples(evaluation, final_origin)
    x_holdout = to_model_matrix(x_holdout, categories)

    model = _make_estimator(parameters)
    model.fit(x_train, train_target, categorical_feature=ID_FEATURES)
    predictions = np.maximum(model.predict(x_holdout), 0)

    output = evaluation[["city_id", "store_id", "product_id", "dt", TARGET]].reset_index(drop=True).copy()
    output = output.rename(columns={TARGET: "actual"})
    output["prediction"] = predictions
    output["model"] = "lightgbm"
    output["fold_origin"] = final_origin.date().isoformat()
    output["horizon_day"] = (output["dt"] - final_origin).dt.days.astype(np.int8)
    output = _attach_mase_scale(panel, output, final_origin)
    holdout_metrics = calculate_metrics(output)
    return model, categories, output, holdout_metrics


def fold_train_metrics(fits: list[FoldFit]) -> dict[str, float]:
    """Summarize in-sample errors across folds for overfit diagnostics."""
    if not fits:
        return {"mae": float("nan"), "rmse": float("nan")}
    return {
        "mae": float(np.mean([fit.train_mae for fit in fits])),
        "rmse": float(np.mean([fit.train_rmse for fit in fits])),
    }
