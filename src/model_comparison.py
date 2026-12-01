"""Compare saved RetailIQ forecasts on identical validation and holdout rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SERIES_KEYS = ["city_id", "store_id", "product_id"]
VALIDATION_KEYS = ["fold_origin", *SERIES_KEYS, "dt"]
HOLDOUT_KEYS = [*SERIES_KEYS, "dt"]
MODEL_LABELS = {
    "prior_week_mean": "Prior-week mean",
    "seasonal_naive_7d": "Seasonal naive (7-day)",
    "last_observed": "Last observed",
    "lightgbm": "LightGBM",
    "lightgbm_tuned": "LightGBM (tuned)",
    "mlp": "MLP",
    "mlp_tuned": "MLP (tuned)",
    "lstm": "LSTM",
    "lstm_tuned": "LSTM (tuned)",
    "timesfm3": "TimesFM 3.0",
}
MODEL_FAMILIES = {
    "prior_week_mean": "Simple baselines",
    "seasonal_naive_7d": "Simple baselines",
    "last_observed": "Simple baselines",
    "lightgbm": "Tree model",
    "lightgbm_tuned": "Tree model",
    "mlp": "Neural networks",
    "mlp_tuned": "Neural networks",
    "lstm": "Neural networks",
    "lstm_tuned": "Neural networks",
    "timesfm3": "Pretrained model",
}
FAMILY_PALETTE = {
    "Simple baselines": "#7A8793",
    "Tree model": "#168C78",
    "Neural networks": "#D66A45",
    "Pretrained model": "#5278A5",
}
LEADER_METRICS = [
    ("mae", "MAE", "min"),
    ("wape_pct", "WAPE", "min"),
    ("rmse", "RMSE", "min"),
    ("macro_series_mae", "Series-average MAE", "min"),
    ("mase", "MASE", "min"),
    ("source_finite_coverage_pct", "Finite prediction coverage", "max"),
    ("shared_row_coverage_pct", "Shared scored-row coverage", "max"),
    ("mase_coverage_pct", "MASE scale coverage", "max"),
]


def _set_plot_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.0,
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "grid.color": "#E4E9ED",
            "grid.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        },
    )


def _model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def _model_family(name: str) -> str:
    return MODEL_FAMILIES.get(name, "Other")


def _read_predictions(path: Path, split: str, keys: list[str]) -> pd.DataFrame:
    """Read only the columns needed to compare saved predictions."""
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    required = [*keys, "actual", "prediction"]
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{path} is missing required prediction columns: {missing}.")

    optional = [column for column in ("mase_scale", "horizon_day") if column in columns]
    frame = pd.read_csv(path, usecols=[*required, *optional])
    for column in ("dt", "fold_origin"):
        if column in keys:
            frame[column] = pd.to_datetime(frame[column], errors="coerce").dt.normalize()
            if frame[column].isna().any():
                raise ValueError(f"{path} has invalid dates in '{column}'.")
    if frame.duplicated(keys).any():
        raise ValueError(f"{path} contains duplicate {split} prediction keys.")
    return frame


def _load_models(metrics_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load every complete saved model, excluding the retired ensemble."""
    validation: dict[str, pd.DataFrame] = {}
    holdout: dict[str, pd.DataFrame] = {}
    for folder in sorted(path for path in metrics_dir.iterdir() if path.is_dir()):
        if folder.name.lower() == "ensemble":
            continue
        validation_path = folder / "validation_predictions.csv"
        holdout_path = folder / "holdout_predictions.csv"
        if validation_path.exists() and holdout_path.exists():
            validation[folder.name] = _read_predictions(
                validation_path, "validation", VALIDATION_KEYS
            )
            holdout[folder.name] = _read_predictions(
                holdout_path, "held-out", HOLDOUT_KEYS
            )
    if len(validation) < 2:
        raise FileNotFoundError(
            f"At least two models with saved validation and holdout predictions are "
            f"required under {metrics_dir}."
        )
    return validation, holdout


def _align_predictions(
    frames: dict[str, pd.DataFrame], keys: list[str], split: str
) -> tuple[dict[str, pd.DataFrame], list[str], int, dict[str, float]]:
    """Intersect forecast keys and finite predictions across every model."""
    filtered = frames
    common_origins: list[str] = []
    if "fold_origin" in keys:
        origin_sets = [
            set(frame["fold_origin"].dt.strftime("%Y-%m-%d"))
            for frame in frames.values()
        ]
        common_origins = sorted(set.intersection(*origin_sets))
        if not common_origins:
            raise ValueError(
                "The saved models have no shared rolling validation origins. "
                "Train or reevaluate models with a consistent --folds setting."
            )
        allowed = pd.to_datetime(common_origins)
        filtered = {
            name: frame.loc[frame["fold_origin"].isin(allowed)].copy()
            for name, frame in frames.items()
        }

    common_keys = next(iter(filtered.values()))[keys].copy()
    for frame in list(filtered.values())[1:]:
        common_keys = common_keys.merge(
            frame[keys], on=keys, how="inner", validate="one_to_one"
        )
    if common_keys.empty:
        raise ValueError(f"The models have no identical {split} target rows.")
    target_count = len(common_keys)

    reference_name = next(iter(filtered))
    reference_actual = common_keys.merge(
        filtered[reference_name][[*keys, "actual"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )["actual"].to_numpy(dtype=float)
    for name, frame in list(filtered.items())[1:]:
        actual = common_keys.merge(
            frame[[*keys, "actual"]], on=keys, how="left", validate="one_to_one"
        )["actual"].to_numpy(dtype=float)
        if not np.isclose(
            reference_actual, actual, rtol=1e-6, atol=1e-7, equal_nan=True
        ).all():
            raise ValueError(
                f"Saved actual values differ for '{name}' on shared {split} rows."
            )

    source_coverage: dict[str, float] = {}
    shared_scored = common_keys
    for name, frame in filtered.items():
        finite = np.isfinite(frame["actual"].to_numpy(dtype=float)) & np.isfinite(
            frame["prediction"].to_numpy(dtype=float)
        )
        source_coverage[name] = float(100 * finite.mean()) if len(frame) else 0.0
        finite_keys = frame.loc[finite, keys]
        shared_scored = shared_scored.merge(
            finite_keys, on=keys, how="inner", validate="one_to_one"
        )
    if shared_scored.empty:
        raise ValueError(f"No finite forecast rows are shared for {split}.")

    aligned = {
        name: frame.merge(shared_scored, on=keys, how="inner", validate="one_to_one")
        for name, frame in filtered.items()
    }
    return aligned, common_origins, target_count, source_coverage


def _score(frame: pd.DataFrame) -> dict[str, float | int]:
    actual = frame["actual"].to_numpy(dtype=float)
    prediction = frame["prediction"].to_numpy(dtype=float)
    valid = np.isfinite(actual) & np.isfinite(prediction)
    scored = frame.loc[valid]
    actual = actual[valid]
    error = prediction[valid] - actual
    absolute_error = np.abs(error)
    result: dict[str, float | int] = {
        "rows_scored": int(valid.sum()),
        "series_scored": int(scored[SERIES_KEYS].drop_duplicates().shape[0]),
        "mae": float(absolute_error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape_pct": (
            float(100 * absolute_error.sum() / np.abs(actual).sum())
            if np.abs(actual).sum()
            else float("nan")
        ),
    }
    per_series = scored[SERIES_KEYS].copy()
    per_series["absolute_error"] = absolute_error
    result["macro_series_mae"] = float(
        per_series.groupby(SERIES_KEYS, observed=True)["absolute_error"].mean().mean()
    )
    if "mase_scale" in scored.columns:
        scales = scored["mase_scale"].to_numpy(dtype=float)
        usable = np.isfinite(scales) & (scales > 0)
        result["mase"] = (
            float(np.mean(absolute_error[usable] / scales[usable]))
            if usable.any()
            else float("nan")
        )
        result["mase_coverage_pct"] = float(100 * usable.mean())
    return result


def _group_scores(
    frames: dict[str, pd.DataFrame], group_column: str
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for model, frame in frames.items():
        grouped = frame.groupby(group_column, observed=True, sort=True)
        for key, group in grouped:
            row: dict[str, Any] = {"model": model, group_column: key}
            row.update(_score(group))
            records.append(row)
    return pd.DataFrame(records)


def _family_leaders(summary: pd.DataFrame) -> list[str]:
    """Return the lowest-MAE validation model from each family."""
    validation = summary.loc[summary["split"] == "Rolling validation"].copy()
    validation["family"] = validation["model"].map(_model_family)
    leaders = (
        validation.sort_values("mae")
        .drop_duplicates("family")
        .sort_values("family")["model"]
        .tolist()
    )
    return leaders


def _format_axis(ax: plt.Axes, value: float, metric: str) -> str:
    return f"{value:.1f}%" if metric == "wape_pct" else f"{value:.4f}"


def _plot_scoreboard(
    summary: pd.DataFrame,
    *,
    split: str,
    origins: list[str],
    output: Path,
    title: str,
) -> None:
    _set_plot_theme()
    current = summary.loc[summary["split"] == split].copy()
    validation_order = (
        summary.loc[summary["split"] == "Rolling validation"]
        .sort_values("mae")["label"]
        .tolist()
    )
    current["family"] = current["model"].map(_model_family)
    current["label"] = pd.Categorical(current["label"], validation_order, ordered=True)
    current.sort_values("label", inplace=True)
    labels = validation_order
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, 0.48 * len(current) + 2)), gridspec_kw={"width_ratios": [1.08, 1]})
    fig.subplots_adjust(left=0.23, right=0.97, top=0.67, bottom=0.11, wspace=0.32)
    fig.suptitle(title, x=0.23, y=0.97, ha="left", fontsize=19, fontweight="bold")
    if split == "Rolling validation":
        scope = f"Shared origins: {', '.join(origins)}"
    else:
        scope = "Later held-out week; shown as a final check, not a tuning target"
    best_validation = summary.loc[summary["split"] == "Rolling validation"].sort_values("mae").iloc[0]
    fig.text(
        0.23,
        0.90,
        f"Validation leader: {best_validation['label']}  |  {int(current['rows_scored'].iloc[0]):,} shared forecasts per model",
        fontsize=10,
        color="#52606d",
    )
    fig.text(0.23, 0.86, scope, fontsize=9, color="#52606d")
    for ax, metric, label in zip(
        axes,
        ("mae", "wape_pct"),
        ("Mean absolute error", "Weighted absolute percentage error"),
    ):
        sns.barplot(
            data=current,
            x=metric,
            y="label",
            hue="family",
            hue_order=list(FAMILY_PALETTE),
            order=labels,
            palette=FAMILY_PALETTE,
            dodge=False,
            errorbar=None,
            ax=ax,
        )
        ax.set_title(label, loc="left", fontsize=12, pad=13)
        ax.set_xlabel("Lower is better")
        ax.set_ylabel("")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        if ax is axes[1]:
            ax.set_yticklabels([])
        values = current.set_index(current["label"].astype(str)).loc[labels, metric]
        for index, value in enumerate(values):
            ax.annotate(
                _format_axis(ax, float(value), metric),
                xy=(float(value), index),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color="#27323A",
            )
        legend = ax.get_legend()
        if ax is axes[0] and legend is not None:
            handles, family_labels = ax.get_legend_handles_labels()
            legend.remove()
            fig.legend(
                handles,
                family_labels,
                title="Model family",
                frameon=False,
                ncol=4,
                loc="upper left",
                bbox_to_anchor=(0.23, 0.80),
            )
        elif legend is not None:
            legend.remove()
    axes[0].set_xlabel("MAE (normalized-sales units)")
    axes[1].set_xlabel("WAPE (%)")
    fig.savefig(output, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_by_horizon(horizon: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    _set_plot_theme()
    leaders = _family_leaders(summary)
    selected = horizon.loc[horizon["model"].isin(leaders)].copy()
    selected["family"] = selected["model"].map(_model_family)
    selected["label"] = selected["model"].map(_model_label)
    labels = (
        selected[["model", "label", "mae"]]
        .drop_duplicates("model")
        .sort_values("mae")["label"]
        .tolist()
    )
    palette = {
        row["label"]: FAMILY_PALETTE[row["family"]]
        for _, row in selected[["model", "label", "family"]].drop_duplicates().iterrows()
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), sharex=True)
    for ax, metric, title, ylabel in (
        (axes[0], "mae", "Typical miss (MAE)", "MAE (normalized-sales units)"),
        (axes[1], "wape_pct", "Error relative to sales (WAPE)", "WAPE (%)"),
    ):
        sns.lineplot(
            data=selected,
            x="horizon_day",
            y=metric,
            hue="label",
            style="label",
            hue_order=labels,
            palette=palette,
            markers=True,
            dashes=False,
            linewidth=2.3,
            markersize=7,
            legend=ax is axes[1],
            ax=ax,
        )
        ax.axvspan(5.5, 7.5, color="#F4C95D", alpha=0.13, zorder=0)
        ax.set_title(title, loc="left", fontsize=12, pad=13)
        ax.set_xlabel("Forecast day (1 = next day)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, 8))
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
    axes[1].legend(title="Best model in each family", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    learned = selected.loc[selected["family"] != "Simple baselines"]
    early = float(learned.loc[learned["horizon_day"].between(1, 5), "mae"].mean())
    late = float(learned.loc[learned["horizon_day"].between(6, 7), "mae"].mean())
    change_pct = 100 * (late / early - 1) if early else float("nan")
    axes[0].text(
        0.03,
        0.97,
        f"Days 6-7: {change_pct:+.0f}% MAE vs days 1-5",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        color="#66562E",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF7D6", "edgecolor": "none"},
    )
    fig.suptitle("Forecasts get harder near the end of the 7-day horizon", x=0.08, y=1.02, ha="left", fontsize=17, fontweight="bold")
    total_rows = int(summary.loc[summary["split"] == "Rolling validation", "rows_scored"].iloc[0])
    fig.text(0.08, -0.005, f"Family leaders only; rolling validation n={total_rows:,}. Shaded area marks forecast days 6-7.", fontsize=9, color="#52606d")
    fig.tight_layout(rect=(0, 0.04, 0.82, 0.95))
    fig.savefig(output, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for _, row in frame.iterrows():
        values = []
        for key, _ in columns:
            value = row[key]
            if pd.isna(value):
                values.append("n/a")
            elif key in {"mae", "rmse", "macro_series_mae", "mase"}:
                values.append(f"{float(value):.4f}")
            elif key == "wape_pct" or key.endswith("coverage_pct"):
                values.append(f"{float(value):.2f}%")
            elif key in {"rows_scored", "series_scored"}:
                values.append(f"{int(value):,}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def _metric_leaders(summary: pd.DataFrame) -> pd.DataFrame:
    """List all exact metric leaders separately for validation and holdout."""
    records: list[dict[str, Any]] = []
    for split in ("Rolling validation", "Held-out evaluation"):
        split_rows = summary.loc[summary["split"] == split]
        for metric, metric_label, direction in LEADER_METRICS:
            if metric not in split_rows:
                continue
            values = pd.to_numeric(split_rows[metric], errors="coerce")
            valid = np.isfinite(values.to_numpy(dtype=float))
            if not valid.any():
                continue
            best_score = float(
                values.loc[valid].min() if direction == "min" else values.loc[valid].max()
            )
            winners = split_rows.loc[
                np.isclose(
                    values.to_numpy(dtype=float), best_score, rtol=1e-10, atol=1e-12
                )
            ]
            for _, winner in winners.iterrows():
                records.append(
                    {
                        "split": split,
                        "metric": metric,
                        "metric_label": metric_label,
                        "direction": direction,
                        "model": winner["model"],
                        "label": winner["label"],
                        "score": float(winner[metric]),
                        "rows_scored": int(winner["rows_scored"]),
                    }
                )
    return pd.DataFrame(records)


def _format_leader_score(metric: str, score: float) -> str:
    return f"{score:.2f}%" if metric.endswith("_pct") else f"{score:.4f}"


def _metric_leaders_table(leaders: pd.DataFrame, summary: pd.DataFrame) -> str:
    records: list[dict[str, str]] = []
    for metric, label, direction in LEADER_METRICS:
        direction_label = "higher" if direction == "max" else "lower"
        row: dict[str, str] = {"Metric": f"{label} ({direction_label} is better)"}
        for split, suffix in (
            ("Rolling validation", "Validation"),
            ("Held-out evaluation", "Held-out"),
        ):
            winners = leaders.loc[
                (leaders["split"] == split) & (leaders["metric"] == metric)
            ]
            if winners.empty:
                row[f"{suffix} leader"] = "n/a"
                row[f"{suffix} score"] = "n/a"
            else:
                leader_names = winners["label"].astype(str).tolist()
                split_model_count = summary.loc[
                    summary["split"] == split, "model"
                ].nunique()
                row[f"{suffix} leader"] = (
                    "All models (tie)"
                    if len(leader_names) == split_model_count
                    else ", ".join(leader_names)
                )
                row[f"{suffix} score"] = _format_leader_score(
                    metric,
                    float(
                        winners["score"].min()
                        if direction == "min"
                        else winners["score"].max()
                    ),
                )
        records.append(row)
    frame = pd.DataFrame(records)
    return _markdown_table(
        frame,
        [
            ("Metric", "Metric and direction"),
            ("Validation leader", "Validation leader"),
            ("Validation score", "Validation score"),
            ("Held-out leader", "Held-out leader"),
            ("Held-out score", "Held-out score"),
        ],
    )


def generate_model_comparison(metrics_dir: Path) -> dict[str, Path]:
    """Align saved forecasts, write comparable metric tables, and render charts."""
    if not metrics_dir.exists():
        raise FileNotFoundError(f"Metrics directory does not exist: {metrics_dir}")
    validation_raw, holdout_raw = _load_models(metrics_dir)
    validation, origins, validation_target_count, val_source_coverage = _align_predictions(
        validation_raw, VALIDATION_KEYS, "rolling validation"
    )
    holdout, _, holdout_target_count, holdout_source_coverage = _align_predictions(
        holdout_raw, HOLDOUT_KEYS, "held-out evaluation"
    )
    comparison_dir = metrics_dir / "model_comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for split, frames, target_count, source_coverage in (
        ("Rolling validation", validation, validation_target_count, val_source_coverage),
        ("Held-out evaluation", holdout, holdout_target_count, holdout_source_coverage),
    ):
        for name, frame in frames.items():
            result: dict[str, Any] = {
                "model": name,
                "label": _model_label(name),
                "split": split,
                "common_target_rows": target_count,
                "source_finite_coverage_pct": source_coverage[name],
                "shared_row_coverage_pct": 100 * len(frame) / target_count,
            }
            result.update(_score(frame))
            summary_rows.append(result)
    summary = pd.DataFrame(summary_rows)
    metric_leaders = _metric_leaders(summary)
    for metric, _, _ in LEADER_METRICS:
        summary[f"leader_{metric}"] = False
        if metric_leaders.empty:
            continue
        winners = metric_leaders.loc[metric_leaders["metric"] == metric]
        for split, group in winners.groupby("split"):
            summary.loc[
                (summary["split"] == split)
                & summary["model"].isin(group["model"]),
                f"leader_{metric}",
            ] = True

    validation_for_groups = {
        name: frame.assign(
            fold_origin=frame["fold_origin"].dt.strftime("%Y-%m-%d"),
            horizon_day=(frame["dt"] - frame["fold_origin"]).dt.days.astype(int),
        )
        for name, frame in validation.items()
    }
    weekly = _group_scores(validation_for_groups, "fold_origin")
    horizon = _group_scores(validation_for_groups, "horizon_day")
    weekly["label"] = weekly["model"].map(_model_label)
    weekly["family"] = weekly["model"].map(_model_family)
    horizon["label"] = horizon["model"].map(_model_label)
    horizon["family"] = horizon["model"].map(_model_family)

    summary_path = comparison_dir / "model_comparison.csv"
    leaders_path = comparison_dir / "model_comparison_metric_leaders.csv"
    weekly_path = comparison_dir / "model_comparison_by_week.csv"
    horizon_path = comparison_dir / "model_comparison_by_horizon.csv"
    summary.to_csv(summary_path, index=False)
    metric_leaders.to_csv(leaders_path, index=False)
    weekly.to_csv(weekly_path, index=False)
    horizon.to_csv(horizon_path, index=False)

    validation_chart = comparison_dir / "validation_leaderboard.png"
    holdout_chart = comparison_dir / "heldout_check.png"
    horizon_chart = comparison_dir / "forecast_horizon.png"
    _plot_scoreboard(
        summary,
        split="Rolling validation",
        origins=origins,
        output=validation_chart,
        title="Which model misses least on the shared validation weeks?",
    )
    _plot_scoreboard(
        summary,
        split="Held-out evaluation",
        origins=[],
        output=holdout_chart,
        title="Model performance on the later held-out week",
    )
    _plot_by_horizon(horizon, summary, horizon_chart)

    ordered_validation = summary.loc[
        summary["split"] == "Rolling validation"
    ].sort_values("mae")
    ordered_holdout = summary.loc[
        summary["split"] == "Held-out evaluation"
    ].sort_values("mae")
    best_validation = ordered_validation.iloc[0]
    best_baseline = ordered_validation.loc[
        ordered_validation["model"].isin(
            {"prior_week_mean", "seasonal_naive_7d", "last_observed"}
        )
    ].iloc[0]
    validation_gain_pct = 100 * (
        best_baseline["mae"] - best_validation["mae"]
    ) / best_baseline["mae"]
    heldout_best = ordered_holdout.iloc[0]
    leaders_table = _metric_leaders_table(metric_leaders, summary)
    family_leaders = _family_leaders(summary)
    representative_horizon = horizon.loc[
        horizon["model"].isin(family_leaders)
        & horizon["family"].ne("Simple baselines")
    ]
    early_horizon_mae = float(
        representative_horizon.loc[
            representative_horizon["horizon_day"].between(1, 5), "mae"
        ].mean()
    )
    late_horizon_mae = float(
        representative_horizon.loc[
            representative_horizon["horizon_day"].between(6, 7), "mae"
        ].mean()
    )
    late_horizon_change_pct = 100 * (late_horizon_mae / early_horizon_mae - 1)
    date_min = min(frame["dt"].min() for frame in validation.values()).date()
    date_max = max(frame["dt"].max() for frame in validation.values()).date()
    val_columns = [
        ("label", "Model"),
        ("mae", "MAE (lower is better)"),
        ("wape_pct", "WAPE (lower is better)"),
        ("rmse", "RMSE (lower is better)"),
        ("macro_series_mae", "Series-average MAE"),
        ("mase", "MASE"),
        ("rows_scored", "Forecasts"),
    ]
    held_columns = [
        ("label", "Model"),
        ("mae", "MAE (lower is better)"),
        ("wape_pct", "WAPE (lower is better)"),
        ("rmse", "RMSE (lower is better)"),
        ("macro_series_mae", "Series-average MAE"),
        ("rows_scored", "Forecasts"),
    ]
    report = f"""# RetailIQ model comparison

This comparison uses saved forecast predictions and fits no models. For each split, every model is scored on the same forecast rows and identical actual sales values. Rows with a non-finite prediction from any model are omitted for all models.

## What stands out

- **{best_validation['label']}** leads rolling validation with MAE **{best_validation['mae']:.4f}**, {validation_gain_pct:.1f}% lower than the strongest simple baseline, **{best_baseline['label']}**.
- On the later held-out week, **{heldout_best['label']}** has MAE **{heldout_best['mae']:.4f}**. Treat this as a final check, not a tuning target.
- The family-leading learned models' average MAE is **{late_horizon_change_pct:+.1f}%** higher on forecast days 6-7 than days 1-5; the horizon chart shows where the gap appears.

## Leader in every metric

{leaders_table}

Coverage metrics are marked higher-is-better and reported separately from error scores. MASE uses a training-only scale.

![Validation leaderboard](validation_leaderboard.png)

## Rolling validation

Shared forecast origins: **{', '.join(origins)}**. Forecast dates: **{date_min} to {date_max}**. Shared sample: **{validation_target_count:,} targets** across **{int(ordered_validation['series_scored'].iloc[0]):,} series**. Predictions from each model cover **{100 * len(validation[next(iter(validation))]) / validation_target_count:.2f}%** of the shared target rows after the finite-row intersection.

Lowest rolling validation MAE: **{ordered_validation.iloc[0]['label']}** ({ordered_validation.iloc[0]['mae']:.4f}).

{_markdown_table(ordered_validation, val_columns)}

![Error by forecast horizon](forecast_horizon.png)

Validation MAE is the primary ranking column; WAPE expresses total absolute error relative to observed sales. Lower values indicate smaller forecast errors. MASE is only reported when a training-only scale is available.

## Held-out evaluation

All models use **{holdout_target_count:,} shared targets** across **{int(ordered_holdout['series_scored'].iloc[0]):,} series** for the final evaluation dates **{min(frame['dt'].min() for frame in holdout.values()).date()} to {max(frame['dt'].max() for frame in holdout.values()).date()}**. Use this later period as a final performance check, not to choose or tune a model.

{_markdown_table(ordered_holdout, held_columns)}

![Held-out metrics](heldout_check.png)

## Reading the comparison

- MAE and RMSE are in normalized-sales units; the source values are not units sold or revenue. WAPE is scale-free and handles zero-sale rows.
- The validation weeks are chronological and common to every model. Older tuned runs may have used these weeks during selection, so row alignment does not remove tuning-selection bias.
- The held-out week is later in time. Differences between validation and held-out scores can reflect changing demand as well as model fit.
- Detailed tables are in `model_comparison.csv`, `model_comparison_metric_leaders.csv`, `model_comparison_by_week.csv`, and `model_comparison_by_horizon.csv` in this directory.
"""
    report_path = comparison_dir / "model_comparison.md"
    report_path.write_text(report, encoding="utf-8")
    return {
        "report": report_path,
        "metrics": summary_path,
        "metric_leaders": leaders_path,
        "validation_chart": validation_chart,
        "holdout_chart": holdout_chart,
        "horizon_chart": horizon_chart,
        "weekly_metrics": weekly_path,
        "horizon_metrics": horizon_path,
    }
