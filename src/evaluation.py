"""Simple model scorecards and easy-to-read diagnostic charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SERIES_KEYS = ["city_id", "store_id", "product_id"]
BASELINE_MODELS = ["prior_week_mean", "seasonal_naive_7d", "last_observed"]
ROW_KEYS = ["fold_origin", *SERIES_KEYS, "dt"]


def calculate_metrics(predictions: pd.DataFrame) -> dict[str, float | int]:
    """Calculate a small set of useful metrics on observed target rows.

    MAE, WAPE, and RMSE describe the overall forecast error. Series-average
    MAE gives each store-product series equal influence, and MASE compares
    errors with each series' own historical weekly-change scale.
    """
    all_actual = predictions["actual"].to_numpy(dtype=float)
    all_predicted = predictions["prediction"].to_numpy(dtype=float)
    valid = np.isfinite(all_actual) & np.isfinite(all_predicted)
    actual = all_actual[valid]
    predicted = all_predicted[valid]
    if actual.size == 0:
        raise ValueError("There are no finite actual/prediction pairs to score.")

    error = predicted - actual
    absolute_error = np.abs(error)
    actual_total = float(np.abs(actual).sum())
    scored_rows = predictions.loc[valid]

    result: dict[str, float | int] = {
        "rows_scored": int(actual.size),
        "series_scored": int(scored_rows[SERIES_KEYS].drop_duplicates().shape[0]),
        "prediction_coverage_pct": float(100 * len(actual) / len(predictions)),
        "mae": float(absolute_error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape_pct": (
            float(100 * absolute_error.sum() / actual_total)
            if actual_total
            else float("nan")
        ),
    }

    # Give each city-store-product series equal influence in this score.
    by_series = scored_rows[SERIES_KEYS].copy()
    by_series["absolute_error"] = absolute_error
    series_scores = by_series.groupby(SERIES_KEYS, observed=True)[
        "absolute_error"
    ].mean()
    result["macro_series_mae"] = float(series_scores.mean())

    # MASE uses scales built from historical values, never the forecast target.
    if "mase_scale" in predictions:
        scales = scored_rows["mase_scale"].to_numpy(dtype=float)
        usable_scale = np.isfinite(scales) & (scales > 0)
        result["mase"] = (
            float(np.mean(absolute_error[usable_scale] / scales[usable_scale]))
            if usable_scale.any()
            else float("nan")
        )
        result["mase_coverage_pct"] = float(100 * usable_scale.mean())

    # Baseline-only diagnostic: show how often the rule needed a fallback.
    if "fallback" in predictions:
        fallback = predictions["fallback"].fillna("none")
        result["fallback_rows"] = int((fallback != "none").sum())
        result["fallback_pct"] = float(100 * (fallback != "none").mean())
    return result


def metrics_by_group(
    predictions: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Calculate extra scores by validation week or forecast day for CSV files."""
    rows: list[dict[str, Any]] = []
    for key, group in predictions.groupby(group_columns, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_columns, key))
        row.update(calculate_metrics(group))
        rows.append(row)
    return pd.DataFrame(rows)


def _best_baseline(
    output_root: Path,
    validation: pd.DataFrame,
) -> tuple[str | None, dict[str, float | int] | None]:
    """Find the strongest existing baseline on these same forecast rows."""
    common_keys = validation[ROW_KEYS].drop_duplicates()
    candidates: list[tuple[str, dict[str, float | int]]] = []
    for name in BASELINE_MODELS:
        path = output_root / name / "validation_predictions.csv"
        if not path.exists():
            continue
        saved = pd.read_csv(path, parse_dates=["dt"])
        shared = saved.merge(common_keys, on=ROW_KEYS, how="inner")
        if len(shared):
            candidates.append((name, calculate_metrics(shared)))
    if not candidates:
        return None, None
    # MAE is the headline error score, so use it consistently for the chart
    # and fit diagnosis. WAPE breaks ties between equally accurate baselines.
    return min(candidates, key=lambda row: (row[1]["mae"], row[1]["wape_pct"]))


def _fit_assessment(
    train_metrics: dict[str, float | int] | None,
    validation_metrics: dict[str, float | int],
    baseline_metrics: dict[str, float | int] | None,
) -> tuple[str, str]:
    """Summarize possible fit problems using MAE and a simple forecast.

    These labels are warning signs, not proof. A harder validation week can
    widen the training-validation gap even when a model is otherwise useful.
    """
    if train_metrics is None:
        return "Rule-based baseline", "Fixed forecast rules do not train."

    train_mae = float(train_metrics["mae"])
    validation_mae = float(validation_metrics["mae"])
    gap_pct = 100 * (validation_mae - train_mae) / max(train_mae, 1e-9)
    gap_story = (
        f"Training MAE is {train_mae:.3f}; validation MAE is {validation_mae:.3f} "
        f"({gap_pct:+.0f}% on later weeks). "
    )

    if gap_pct >= 35:
        label = "Possible overfitting"
        explanation = (
            "The validation miss is much larger than the training miss. A harder week or time change "
            "can also cause this gap, so treat it as a warning."
        )
    elif baseline_metrics is not None and validation_mae >= float(baseline_metrics["mae"]):
        label = "Possible underfitting or weak features"
        explanation = (
            "The model did not beat the best simple forecast on these validation weeks, and the fit gap "
            "is not large. It may need more useful features or a better structure."
        )
    elif baseline_metrics is not None and gap_pct <= 20:
        label = "Reasonably fitted on these weeks"
        explanation = (
            "The training and validation misses are fairly close, and validation MAE beats the best "
            "simple forecast. This is a healthy signal, not proof of future performance."
        )
    elif baseline_metrics is None and gap_pct <= 20:
        label = "No strong overfitting signal"
        explanation = "Training and validation errors are fairly close; no simple baseline was available."
    else:
        label = "Mixed fit signal"
        explanation = (
            "The validation gap is noticeable but not decisive. Compare the rolling weeks and the final "
            "held-out score before drawing a conclusion."
        )
    return label, gap_story + explanation


def _make_charts(
    validation: pd.DataFrame,
    diagrams: Path,
    train_metrics: dict[str, float | int] | None,
    baseline_metrics: dict[str, float | int] | None,
    learning_curve: pd.DataFrame | None,
) -> None:
    """Create readable Seaborn charts for forecast quality and model fit."""
    diagrams.mkdir(parents=True, exist_ok=True)
    by_day = metrics_by_group(validation, ["horizon_day"])
    by_day["horizon_day"] = by_day["horizon_day"].astype(int).astype(str)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(
        data=by_day,
        x="horizon_day",
        y="mae",
        color="#4C8C79",
        errorbar=None,
        ax=ax,
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_title("Rolling validation: average miss by forecast day")
    ax.set_xlabel("Day after the forecast starts")
    ax.set_ylabel("Average miss (MAE; lower is better)")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(diagrams / "error_by_forecast_day.png", dpi=150)
    plt.close(fig)

    # Sales have a long right tail, so raw points overlap and hide most rows.
    # Equal-frequency groups make a compact chart of typical forecasts.
    scored = validation.loc[
        np.isfinite(validation["actual"]) & np.isfinite(validation["prediction"]),
        ["actual", "prediction"],
    ].copy()
    if scored["actual"].nunique() > 1:
        scored["actual_group"] = pd.qcut(
            scored["actual"], q=10, duplicates="drop"
        )
    else:
        scored["actual_group"] = "All forecasts"
    forecast_summary = (
        scored.groupby("actual_group", observed=True)
        .agg(
            actual_median=("actual", "median"),
            predicted_median=("prediction", "median"),
        )
        .sort_values("actual_median")
        .reset_index(drop=True)
    )
    upper = float(
        max(
            forecast_summary["actual_median"].max(),
            forecast_summary["predicted_median"].max(),
        )
    )
    upper = upper if np.isfinite(upper) and upper > 0 else 1.0

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.lineplot(
        data=forecast_summary,
        x="actual_median",
        y="predicted_median",
        marker="o",
        color="#267A72",
        label="Forecast median",
        ax=ax,
    )
    ax.plot(
        [0, upper],
        [0, upper],
        color="#444444",
        linestyle="--",
        label="Perfect forecast",
    )
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Rolling validation: do forecasts follow actual sales?")
    ax.set_xlabel("Actual normalized sales (group median)")
    ax.set_ylabel("Predicted normalized sales (group median)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.text(
        0.5,
        0.015,
        f"Each point is a group median ({len(forecast_summary)} groups; "
        f"{len(scored):,} forecasts).\nBelow the line = underforecast; above = overforecast.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(diagrams / "forecast_diagnostics.png", dpi=150)
    plt.close(fig)

    if train_metrics is None:
        return

    validation_metrics = calculate_metrics(validation)
    diagnosis, _ = _fit_assessment(train_metrics, validation_metrics, baseline_metrics)
    fit_rows = pd.DataFrame(
        [
            {"score": "Training examples", "mae": float(train_metrics["mae"])},
            {"score": "Later validation weeks", "mae": float(validation_metrics["mae"])},
        ]
    )
    palette = {"Training examples": "#6285C5", "Later validation weeks": "#E18B4A"}

    has_learning_curve = learning_curve is not None and not learning_curve.empty
    fig, axes = plt.subplots(
        1,
        2 if has_learning_curve else 1,
        figsize=(12 if has_learning_curve else 7, 4.8),
        squeeze=False,
    )
    fit_ax = axes[0, 0]
    sns.barplot(
        data=fit_rows,
        x="mae",
        y="score",
        hue="score",
        palette=palette,
        legend=False,
        errorbar=None,
        ax=fit_ax,
    )
    for bars in fit_ax.containers:
        fit_ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    if baseline_metrics is not None:
        fit_ax.axvline(
            baseline_metrics["mae"],
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            label=f"Best simple forecast ({baseline_metrics['mae']:.3f})",
        )
        fit_ax.legend(frameon=False, fontsize=8)
    fit_ax.set_title(f"Fit check: {diagnosis}")
    fit_ax.set_xlabel("Average miss (MAE; lower is better)")
    fit_ax.set_ylabel("")
    fit_ax.grid(axis="x", alpha=0.2)
    fit_ax.set_axisbelow(True)

    if has_learning_curve:
        curve_ax = axes[0, 1]
        sns.lineplot(
            data=learning_curve,
            x="iteration",
            y="loss",
            hue="split",
            units="fold",
            estimator=None,
            errorbar=None,
            alpha=0.65,
            linewidth=1.2,
            ax=curve_ax,
        )
        curve_ax.set_title("LightGBM training and validation loss")
        curve_ax.set_xlabel("Boosting round")
        curve_ax.set_ylabel("L1 loss (MAE; lower is better)")
        curve_ax.legend(title="Data", frameon=False)
        curve_ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(diagrams / "fit_diagnostics.png", dpi=150)
    plt.close(fig)


METRIC_DESCRIPTIONS = [
    ("mae", "MAE", "Average miss in normalized-sales units. Lower is better."),
    ("wape_pct", "WAPE", "Total error as a share of total actual sales. Lower is better."),
    ("rmse", "RMSE", "Like MAE, but gives large misses more weight. Lower is better."),
    ("macro_series_mae", "Series-average MAE", "Gives each store-product series equal weight. Lower is better."),
    ("mase", "MASE", "Error relative to each series' historical weekly-change scale. Below 1 is better."),
    ("mase_coverage_pct", "MASE coverage", "Share of forecasts with a usable historical scale."),
    ("prediction_coverage_pct", "Prediction coverage", "Share of target rows with a usable prediction; aim for 100%."),
    ("fallback_pct", "Baseline fallback share", "Share of rule-based forecasts that needed a fallback."),
]

PERCENT_METRICS = {
    "wape_pct",
    "prediction_coverage_pct",
    "mase_coverage_pct",
    "fallback_pct",
}


def _format_score(value: Any, metric_name: str) -> str:
    """Format one score consistently and label undefined values clearly."""
    if value is None or pd.isna(value):
        return "n/a"
    if metric_name in PERCENT_METRICS:
        return f"{float(value):.2f}%"
    return f"{float(value):.4f}"


def _metric_table(validation: dict[str, float | int], holdout: dict[str, float | int]) -> str:
    """Show applicable regression metrics with one-line explanations."""
    lines = [
        "| Metric | Rolling validation | Final held-out week | What it tells us |",
        "| --- | ---: | ---: | --- |",
    ]
    for key, label, description in METRIC_DESCRIPTIONS:
        if key not in validation:
            continue
        lines.append(
            f"| {label} | {_format_score(validation.get(key), key)} | "
            f"{_format_score(holdout.get(key), key)} | {description} |"
        )
    return "\n".join(lines)


def write_model_report(
    model_name: str,
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    notes: list[str],
    output_root: Path,
    *,
    train_metrics: dict[str, float | int] | None = None,
    parameters: dict[str, Any] | None = None,
    tuning_results: pd.DataFrame | None = None,
    feature_importance: pd.DataFrame | None = None,
    learning_curve: pd.DataFrame | None = None,
) -> dict[str, dict[str, float | int]]:
    """Save one short readable scorecard and keep detailed files beside it."""
    folder = output_root / model_name
    diagrams = folder / "diagrams"
    folder.mkdir(parents=True, exist_ok=True)

    validation.to_csv(folder / "validation_predictions.csv", index=False)
    holdout.to_csv(folder / "holdout_predictions.csv", index=False)
    validation_metrics = calculate_metrics(validation)
    holdout_metrics = calculate_metrics(holdout) if len(holdout) else {}

    # Keep these breakdowns available without putting every number in metrics.md.
    metrics_by_group(validation, ["fold_origin"]).to_csv(
        folder / "validation_by_week.csv", index=False
    )
    metrics_by_group(validation, ["horizon_day"]).to_csv(
        folder / "validation_by_forecast_day.csv", index=False
    )

    baseline_name = None
    baseline_metrics = None
    if model_name not in BASELINE_MODELS:
        baseline_name, baseline_metrics = _best_baseline(output_root, validation)
    _make_charts(
        validation,
        diagrams,
        train_metrics,
        baseline_metrics,
        learning_curve,
    )

    # Keep run settings and technical diagnostics available for later work.
    if train_metrics is not None:
        (folder / "train_metrics.json").write_text(
            json.dumps(train_metrics, indent=2), encoding="utf-8"
        )
    (folder / "parameters.json").write_text(
        json.dumps(parameters or {}, indent=2, default=str), encoding="utf-8"
    )
    (folder / "run_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8"
    )
    if tuning_results is not None:
        tuning_results.to_csv(folder / "hyperparameter_search.csv", index=False)
    if feature_importance is not None:
        feature_importance.to_csv(folder / "feature_importance.csv", index=False)
    if learning_curve is not None and not learning_curve.empty:
        learning_curve.to_csv(folder / "learning_curve.csv", index=False)

    if baseline_metrics is not None:
        baseline_mae = float(baseline_metrics["mae"])
        model_mae = float(validation_metrics["mae"])
        mae_change = model_mae - baseline_mae
        if mae_change < 0:
            baseline_result = f"MAE is {abs(mae_change):.3f} lower"
        elif mae_change > 0:
            baseline_result = f"MAE is {mae_change:.3f} higher"
        else:
            baseline_result = "MAE is the same"
        baseline_story = (
            f"Compared with {baseline_name.replace('_', ' ')}, {baseline_result} "
            f"({model_mae:.3f} vs {baseline_mae:.3f}) on the same forecast rows. "
            f"Its WAPE is {validation_metrics['wape_pct']:.2f}% vs "
            f"{baseline_metrics['wape_pct']:.2f}%."
        )
    else:
        if model_name in BASELINE_MODELS:
            baseline_story = "Compare this rule's score with the other baseline and learned-model scorecards."
        else:
            baseline_story = "A simple-baseline score was not available for these exact forecast rows."

    if learning_curve is not None and not learning_curve.empty:
        loss_story = (
            "LightGBM learns by minimizing L1 loss, which is mean absolute error. Lower validation loss is better. "
            "If training loss falls while validation loss stops falling or rises, the model may be overfitting."
        )
    elif train_metrics is None:
        loss_story = "A fixed baseline has no training loss curve."
    else:
        loss_story = "Training used L1 loss (mean absolute error). The fit chart shows the final training-validation gap."

    if tuning_results is not None and not tuning_results.empty:
        selected_trial = tuning_results.iloc[0]
        selected_label = (
            "the untuned defaults"
            if bool(selected_trial["is_default"])
            else "a tuned setting"
        )
        tuning_story = (
            f"The search compared {len(tuning_results)} settings on the first validation week. "
            "It then rechecked the top search candidates and the untuned defaults on the same later weeks. "
            f"The selected choice was {selected_label}, with confirmation MAE "
            f"{float(selected_trial['confirmation_mae']):.3f}. It cannot score worse than the untuned "
            "defaults on those confirmation weeks by MAE. WAPE and L1 break ties. "
            "`hyperparameter_search.csv` shows every search score and the confirmed candidates. "
            "The separate held-out evaluation week was not used to choose settings."
        )
    else:
        tuning_story = ""

    if train_metrics is None:
        fit_story = (
            "This is a rule-based forecast, so overfitting and underfitting do not apply. "
            "Its validation scores are the benchmark for learned models."
        )
        fit_visual = "No training-fit chart is needed for a rule-based forecast."
        fit_chart_note = ""
        fit_explanation = "Compare this rule's MAE and WAPE with the other model scorecards."
    else:
        _, fit_story = _fit_assessment(
            train_metrics, validation_metrics, baseline_metrics
        )
        fit_visual = "![Training error, validation error, and learning curves](diagrams/fit_diagnostics.png)"
        if learning_curve is not None and not learning_curve.empty:
            fit_chart_note = (
                "Left: the dashed line is the best simple forecast. Right: each pair of lines shows one validation week; "
                "falling training loss with validation loss that stops falling or rises is an overfitting warning."
            )
        else:
            fit_chart_note = "The dashed line is the best simple forecast; shorter bars mean smaller misses."
        fit_explanation = (
            "Fit labels are practical clues, not a guarantee. A changing sales period can create a gap, "
            "and one validation setup cannot prove performance on every future week."
        )

    origins = sorted(validation["fold_origin"].astype(str).unique())
    validation_scope = (
        f"Rolling validation: {validation_metrics['rows_scored']:,} forecasts across "
        f"{validation_metrics['series_scored']:,} series and {len(origins)} weeks "
        f"(origins: {', '.join(origins)})."
    )
    if holdout_metrics:
        holdout_dates = (
            f"{pd.to_datetime(holdout['dt']).min().date()} to "
            f"{pd.to_datetime(holdout['dt']).max().date()}"
        )
        holdout_scope = (
            f"Final evaluation: {holdout_metrics['rows_scored']:,} forecasts across "
            f"{holdout_metrics['series_scored']:,} series ({holdout_dates})."
        )
    else:
        holdout_scope = "No final held-out score is available."
    evaluation_note = (
        f"The final evaluation week is reported after model settings were chosen. "
        "Do not use it for further tuning."
        if holdout_metrics
        else "No final held-out score is available."
    )
    report = f"""# {model_name.replace('_', ' ').title()} results

## How well did it do?

{_metric_table(validation_metrics, holdout_metrics)}

MAE is the average size of a miss, in normalized-sales units. WAPE is total error compared with total observed sales. Lower is better for all error metrics; prediction coverage should be near 100%.

Sales are globally normalized in the source data; they are not units sold or revenue. This is a continuous regression problem, so classification scores and log loss do not apply. WAPE is used instead of MAPE because some recorded sales are zero.

{validation_scope} {holdout_scope} Compare models on the same validation origins; the final evaluation is a later, separate period. {baseline_story}

## Is it overfitting, underfitting, or reasonably fitted?

{fit_story}

{fit_visual}

{fit_chart_note}

{fit_explanation}

## What does the loss curve show?

{loss_story}

{tuning_story}

## Does forecast error change over the 7 forecast days?

![Average miss by forecast day](diagrams/error_by_forecast_day.png)

## Do forecasts follow actual sales?

![Median predicted sales compared with median actual sales](diagrams/forecast_diagnostics.png)

Each point summarizes a similarly sized group of actual sales. Points close to the dashed line have typical predictions close to typical actuals; points below it indicate underforecasting, and points above it indicate overforecasting. The scorecard metrics still use every scored row.

## Final evaluation

{evaluation_note}

## Optional details

Predictions and scores by validation week or forecast day are saved as CSV files. Chosen model settings are in `parameters.json`. Rows with missing dates are unknown and are not treated as zero.
"""
    (folder / "metrics.md").write_text(report, encoding="utf-8")
    return {"validation": validation_metrics, "holdout": holdout_metrics}
