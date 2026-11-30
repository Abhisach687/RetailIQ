"""Data loading and leakage-safe features for seven-day retail forecasts.

The source files are sparse panels: a missing series/date row is unknown, not
zero sales. A dense lookup table is used internally only to make exact calendar
lookups fast; missing observations stay NaN in that table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SERIES_KEYS = ["city_id", "store_id", "product_id"]
ID_FEATURES = [
    "city_id",
    "store_id",
    "product_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
]
TARGET = "sale_amount"
LAGS = (1, 7, 14, 28)
HORIZON_DAYS = 7


def load_dataset(path: Path) -> pd.DataFrame:
    """Load scalar fields required by the daily forecast model.

    The Parquet files also contain 24-value hourly lists. They are deliberately
    left out: target-day hourly sales would leak the answer, while past stockout
    information is already available as a scalar daily count. Selecting only
    the needed columns avoids turning nested lists into Python object values.
    """
    columns = [*ID_FEATURES, "dt", TARGET, "stock_hour6_22_cnt"]
    frame = pd.read_parquet(path, columns=columns)
    frame["dt"] = pd.to_datetime(frame["dt"], errors="raise")
    frame[ID_FEATURES] = frame[ID_FEATURES].astype(np.int32)
    frame[TARGET] = frame[TARGET].astype(np.float32)
    frame["stock_hour6_22_cnt"] = frame["stock_hour6_22_cnt"].astype(np.int16)
    return frame


def validate_datasets(train: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    """Check required columns, value ranges, keys, and the chronological split."""
    required = {*ID_FEATURES, "dt", TARGET, "stock_hour6_22_cnt"}
    for name, frame in (("training", train), ("evaluation", evaluation)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} data is missing required columns: {sorted(missing)}")
        if frame[TARGET].isna().any():
            raise ValueError(f"{name} data contains missing target values.")
        if frame[[*SERIES_KEYS, "dt"]].duplicated().any():
            raise ValueError(f"{name} data contains duplicate series/date keys.")
        if not np.isfinite(frame[TARGET].to_numpy(dtype=float)).all():
            raise ValueError(f"{name} data contains a non-finite target value.")
        if (frame[TARGET] < 0).any():
            raise ValueError(f"{name} data contains negative normalized sales.")
        if not frame["stock_hour6_22_cnt"].between(0, 16).all():
            raise ValueError(
                f"{name} stock_hour6_22_cnt values must be from 0 through 16."
            )

    train_end = train["dt"].max().normalize()
    evaluation_start = evaluation["dt"].min().normalize()
    if evaluation_start != train_end + pd.Timedelta(days=1):
        raise ValueError(
            "The evaluation period must begin the day after the training period ends."
        )
    days = (evaluation["dt"].max() - evaluation["dt"].min()).days + 1
    if days != HORIZON_DAYS:
        raise ValueError(f"Expected a {HORIZON_DAYS}-day evaluation window, found {days} days.")


@dataclass
class RetailPanel:
    """A compact exact-date lookup for sales and past stockout history."""

    frame: pd.DataFrame

    def __post_init__(self) -> None:
        # Row order is not needed for exact-date lookups; resetting the index
        # avoids making a second full copy of this multi-million-row table.
        self.frame.reset_index(drop=True, inplace=True)
        self.start_date = self.frame["dt"].min().normalize()
        self.end_date = self.frame["dt"].max().normalize()
        self.number_of_days = (self.end_date - self.start_date).days + 1

        # Each series receives one integer row in the lookup arrays.
        series_code, series_keys = pd.factorize(
            pd.MultiIndex.from_frame(self.frame[SERIES_KEYS]), sort=True
        )
        self.series_keys = series_keys
        self.series_code = series_code.astype(np.int32, copy=False)
        self.day_index = (self.frame["dt"] - self.start_date).dt.days.to_numpy(np.int32)
        self.number_of_series = int(self.series_code.max()) + 1

        # NaN means the date was not observed. It is never changed to zero.
        shape = (self.number_of_series, self.number_of_days)
        self.sales = np.full(shape, np.nan, dtype=np.float32)
        self.stockouts = np.full(shape, np.nan, dtype=np.float32)
        self.sales[self.series_code, self.day_index] = self.frame[TARGET].to_numpy(np.float32)
        self.stockouts[self.series_code, self.day_index] = self.frame[
            "stock_hour6_22_cnt"
        ].to_numpy(np.float32)

        # Prefix sums let us calculate seven-day summaries without filling gaps.
        sales_observed = np.isfinite(self.sales)
        stockout_observed = np.isfinite(self.stockouts)
        self.sales_sum_prefix = np.pad(
            np.where(sales_observed, self.sales, 0).cumsum(axis=1, dtype=np.float32),
            ((0, 0), (1, 0)),
        )
        self.sales_count_prefix = np.pad(
            sales_observed.astype(np.int16).cumsum(axis=1, dtype=np.int32),
            ((0, 0), (1, 0)),
        )
        self.stockout_sum_prefix = np.pad(
            np.where(stockout_observed, self.stockouts, 0).cumsum(axis=1, dtype=np.float32),
            ((0, 0), (1, 0)),
        )
        self.stockout_count_prefix = np.pad(
            stockout_observed.astype(np.int16).cumsum(axis=1, dtype=np.int32),
            ((0, 0), (1, 0)),
        )

    def make_features(
        self,
        rows: pd.DataFrame,
        horizon_days: np.ndarray | pd.Series,
    ) -> pd.DataFrame:
        """Build features for target rows using only data before each origin.

        `horizon_days` is the number of days after the forecast origin. For
        training examples it is assigned by weekday, creating historical
        forecast snapshots with each of the seven horizons represented.
        """
        horizons = np.asarray(horizon_days, dtype=np.int16)
        if len(horizons) != len(rows) or ((horizons < 1) | (horizons > 7)).any():
            raise ValueError("Each row needs a forecast horizon from 1 to 7 days.")

        target_dates = pd.to_datetime(rows["dt"])
        target_days = (target_dates - self.start_date).dt.days.to_numpy(np.int32)
        # Map identifiers instead of assuming this is a slice of the training
        # frame. That also supports the separate evaluation parquet file.
        row_keys = pd.MultiIndex.from_frame(rows[SERIES_KEYS])
        series_codes = self.series_keys.get_indexer(row_keys).astype(np.int32)
        if (series_codes < 0).any():
            raise ValueError("A forecast row contains a series with no training history.")
        origin_days = target_days - horizons

        features = rows[ID_FEATURES].reset_index(drop=True).copy()
        features["horizon_day"] = horizons.astype(np.int8)

        # Calendar features are known before the forecast begins.
        weekday = target_dates.dt.dayofweek.to_numpy(dtype=np.float32)
        year_position = (
            target_dates.dt.dayofyear.to_numpy(dtype=np.float32) - 1
        ) / 365.25
        features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7).astype(np.float32)
        features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7).astype(np.float32)
        features["year_sin"] = np.sin(2 * np.pi * year_position).astype(np.float32)
        features["year_cos"] = np.cos(2 * np.pi * year_position).astype(np.float32)

        # Lags are measured back from the target date, as in the feature notebook.
        # If a lag date is after the forecast origin, keep it missing instead of
        # reading a sale that would not yet be known.
        for lag in LAGS:
            source_days = target_days - lag
            values = np.full(len(rows), np.nan, dtype=np.float32)
            valid = (source_days >= 0) & (source_days <= origin_days)
            values[valid] = self.sales[series_codes[valid], source_days[valid]]
            features[f"sales_lag_{lag}d"] = values

        # The prior week is [origin - 7, origin), excluding the origin itself.
        start_days = origin_days - 7
        valid_window = (origin_days > 0) & (origin_days <= self.number_of_days)
        row_ids = np.arange(len(rows))
        sales_sum = np.zeros(len(rows), dtype=np.float32)
        sales_count = np.zeros(len(rows), dtype=np.int16)
        stockout_sum = np.zeros(len(rows), dtype=np.float32)
        stockout_count = np.zeros(len(rows), dtype=np.int16)
        valid_rows = row_ids[valid_window]
        valid_series = series_codes[valid_window]
        # Clamp at the first dataset date. The observed-day count still exposes
        # that these early windows contain less than seven days of history.
        starts = np.maximum(start_days[valid_window], 0)
        ends = origin_days[valid_window]

        sales_sum[valid_window] = (
            self.sales_sum_prefix[valid_series, ends]
            - self.sales_sum_prefix[valid_series, starts]
        )
        sales_count[valid_window] = (
            self.sales_count_prefix[valid_series, ends]
            - self.sales_count_prefix[valid_series, starts]
        ).astype(np.int16)
        stockout_sum[valid_window] = (
            self.stockout_sum_prefix[valid_series, ends]
            - self.stockout_sum_prefix[valid_series, starts]
        )
        stockout_count[valid_window] = (
            self.stockout_count_prefix[valid_series, ends]
            - self.stockout_count_prefix[valid_series, starts]
        ).astype(np.int16)

        features["observed_days_prev_7d"] = sales_count
        features["sales_mean_prev_7d"] = np.divide(
            sales_sum,
            sales_count,
            out=np.full(len(rows), np.nan, dtype=np.float32),
            where=sales_count > 0,
        )
        features["stockout_hours_mean_prev_7d"] = np.divide(
            stockout_sum,
            stockout_count,
            out=np.full(len(rows), np.nan, dtype=np.float32),
            where=stockout_count > 0,
        )
        features["dt"] = target_dates.to_numpy()

        # This guard catches accidental future-looking feature changes.
        for lag in LAGS:
            source_days = target_days - lag
            future_rows = source_days > origin_days
            column = f"sales_lag_{lag}d"
            if future_rows.any() and features.loc[future_rows, column].notna().any():
                raise AssertionError(
                    f"A {lag}-day sales lag uses a date after the forecast origin."
                )
        return features

    def training_examples(
        self,
        cutoff: pd.Timestamp,
        max_rows: int,
        random_state: int,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Make historical origin/horizon examples with a reproducible row cap."""
        eligible_indices = np.flatnonzero(
            self.frame["dt"].to_numpy() <= np.datetime64(cutoff)
        )
        if max_rows > 0 and len(eligible_indices) > max_rows:
            randomizer = np.random.default_rng(random_state)
            chosen = np.sort(randomizer.choice(eligible_indices, size=max_rows, replace=False))
            candidates = self.frame.iloc[chosen]
        else:
            candidates = self.frame.iloc[eligible_indices]
        labels = candidates[TARGET].reset_index(drop=True).astype(np.float32)
        horizons = candidates["dt"].dt.dayofweek.to_numpy(np.int16) + 1
        features = self.make_features(candidates, horizons)
        return features, labels

    def forecast_examples(
        self,
        targets: pd.DataFrame,
        origin: pd.Timestamp,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Make features for a single seven-day forecast window."""
        horizons = (targets["dt"] - origin).dt.days.to_numpy(np.int16)
        if ((horizons < 1) | (horizons > HORIZON_DAYS)).any():
            raise ValueError("Forecast targets must fall within the next seven days.")
        features = self.make_features(targets, horizons)
        return features, targets[TARGET].reset_index(drop=True).astype(np.float32)

    def seasonal_naive_scales(self, origin: pd.Timestamp) -> np.ndarray:
        """Return each series' historical mean absolute 7-day change.

        This is the denominator used by MASE. Only observed pairs exactly seven
        calendar days apart and available by the origin contribute to the scale.
        """
        origin_day = (origin.normalize() - self.start_date).days
        end_day = min(origin_day, self.number_of_days - 1)
        scales = np.full(self.number_of_series, np.nan, dtype=np.float32)
        if end_day < 7:
            return scales

        current = self.sales[:, 7 : end_day + 1]
        previous_week = self.sales[:, : end_day + 1 - 7]
        observed_pairs = np.isfinite(current) & np.isfinite(previous_week)
        pair_counts = observed_pairs.sum(axis=1)
        absolute_changes = np.where(observed_pairs, np.abs(current - previous_week), 0)
        change_totals = absolute_changes.sum(axis=1, dtype=np.float64)
        np.divide(
            change_totals,
            pair_counts,
            out=scales,
            where=pair_counts > 0,
        )
        return scales

    def baseline_history(self, origin: pd.Timestamp) -> dict[str, np.ndarray]:
        """Return prior-week means and latest observed values for all series."""
        origin_day = (origin.normalize() - self.start_date).days
        start_day = origin_day - 7
        codes = np.arange(self.number_of_series)
        result: dict[str, np.ndarray] = {}

        if origin_day > 0 and origin_day <= self.number_of_days:
            sum_values = (
                self.sales_sum_prefix[codes, origin_day]
                - self.sales_sum_prefix[codes, max(start_day, 0)]
            )
            counts = (
                self.sales_count_prefix[codes, origin_day]
                - self.sales_count_prefix[codes, max(start_day, 0)]
            )
        else:
            sum_values = np.zeros(self.number_of_series, dtype=np.float32)
            counts = np.zeros(self.number_of_series, dtype=np.int32)
        means = np.divide(
            sum_values,
            counts,
            out=np.full(self.number_of_series, np.nan, dtype=np.float32),
            where=counts > 0,
        )

        # Find the most recent observed value at or before the origin per series.
        last_day = min(origin_day, self.number_of_days - 1)
        last_values = np.full(self.number_of_series, np.nan, dtype=np.float32)
        for series in range(self.number_of_series):
            observed_days = np.flatnonzero(np.isfinite(self.sales[series, : last_day + 1]))
            if len(observed_days):
                last_values[series] = self.sales[series, observed_days[-1]]

        result["prior_week_mean"] = means
        result["prior_week_observed_days"] = counts.astype(np.int8)
        result["last_observed"] = last_values
        result["series_codes"] = self.series_code
        result["day_index"] = self.day_index
        return result


def attach_mase_scale(
    panel: RetailPanel,
    predictions: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """Attach each forecast row's training-only weekly-change scale for MASE."""
    row_keys = pd.MultiIndex.from_frame(predictions[SERIES_KEYS])
    series_codes = panel.series_keys.get_indexer(row_keys)
    if (series_codes < 0).any():
        raise ValueError("A forecast row contains a series with no training history.")
    scales_by_series = panel.seasonal_naive_scales(origin)
    predictions["mase_scale"] = scales_by_series[series_codes]
    return predictions


def get_validation_origins(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    number_of_folds: int = 3,
) -> list[pd.Timestamp]:
    """Return the most recent Sundays with a complete seven-day training window."""
    if number_of_folds < 1:
        raise ValueError("number_of_folds must be at least one.")
    # The final validation target week ends on the final training date. Keep
    # the following evaluation week completely outside rolling validation.
    latest_origin = evaluation["dt"].min().normalize() - pd.Timedelta("8 days")
    if latest_origin.dayofweek != 6:
        raise ValueError("The seven-day evaluation window must begin on a Monday.")
    origins = [latest_origin - pd.Timedelta(f"{7 * offset} days") for offset in range(number_of_folds)]
    return list(reversed(origins))


def rows_for_window(
    frame: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """Select observed target rows in the seven calendar days after an origin."""
    end = origin + pd.Timedelta(f"{HORIZON_DAYS} days")
    return frame.loc[(frame["dt"] > origin) & (frame["dt"] <= end)].copy()
