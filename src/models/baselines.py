"""Simple forecasts that provide a useful benchmark for learned models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import RetailPanel, SERIES_KEYS, TARGET


BASELINE_NAMES = ["prior_week_mean", "seasonal_naive_7d", "last_observed"]


def forecast_baselines(
    panel: RetailPanel,
    targets: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """Predict target rows with three simple, origin-safe forecasting rules.

    Missing historical values fall back to the most recent observation, then
    the prior-week mean, and finally the training median available by origin.
    Every fallback is labeled so its frequency can be reviewed.
    """
    history = panel.baseline_history(origin)
    seasonal_scales = panel.seasonal_naive_scales(origin)
    row_keys = pd.MultiIndex.from_frame(targets[SERIES_KEYS])
    series_codes = panel.series_keys.get_indexer(row_keys).astype(np.int32)
    if (series_codes < 0).any():
        raise ValueError("A baseline target contains a series with no training history.")

    target_dates = pd.to_datetime(targets["dt"])
    target_days = (target_dates - panel.start_date).dt.days.to_numpy(np.int32)
    origin_day = (origin.normalize() - panel.start_date).days
    global_median = float(
        panel.frame.loc[panel.frame["dt"] <= origin, TARGET].median()
    )

    last = history["last_observed"][series_codes]
    recent_mean = history["prior_week_mean"][series_codes]
    global_fallback = np.full(len(targets), global_median, dtype=np.float32)

    # Seasonal naive uses the exact same calendar date one week earlier.
    seasonal_source_days = target_days - 7
    seasonal = np.full(len(targets), np.nan, dtype=np.float32)
    valid_source = (seasonal_source_days >= 0) & (
        seasonal_source_days < panel.number_of_days
    )
    seasonal[valid_source] = panel.sales[
        series_codes[valid_source], seasonal_source_days[valid_source]
    ]

    forecasts: list[pd.DataFrame] = []
    for name, raw_prediction in (
        ("prior_week_mean", recent_mean),
        ("seasonal_naive_7d", seasonal),
        ("last_observed", last),
    ):
        prediction = raw_prediction.copy()
        fallback = np.full(len(targets), "none", dtype=object)
        missing = ~np.isfinite(prediction)

        # Last observation is the first fallback for a missing rule value.
        use_last = missing & np.isfinite(last)
        prediction[use_last] = last[use_last]
        fallback[use_last] = "last_observed"
        missing = ~np.isfinite(prediction)

        # Then use the prior-week mean, if one was not the original rule.
        use_mean = missing & np.isfinite(recent_mean)
        prediction[use_mean] = recent_mean[use_mean]
        fallback[use_mean] = "prior_week_mean"
        missing = ~np.isfinite(prediction)
        prediction[missing] = global_fallback[missing]
        fallback[missing] = "global_training_median"

        output = targets[[*SERIES_KEYS, "dt", TARGET]].reset_index(drop=True).copy()
        output = output.rename(columns={TARGET: "actual"})
        output["prediction"] = np.maximum(prediction, 0)
        output["model"] = name
        output["fold_origin"] = origin.date().isoformat()
        output["horizon_day"] = (target_dates - origin).dt.days.to_numpy(np.int8)
        output["fallback"] = fallback
        output["mase_scale"] = seasonal_scales[series_codes]
        forecasts.append(output)

    return pd.concat(forecasts, ignore_index=True)
