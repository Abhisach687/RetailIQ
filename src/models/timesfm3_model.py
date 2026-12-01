"""Zero-shot TimesFM 3.0 forecasts for RetailIQ's daily sales series.

TimesFM 3.0 is a pretrained model. This module downloads its public PyTorch
checkpoint when needed and runs inference; it does not fine-tune the weights.
The checkpoint weights have a non-commercial, non-production license.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data import HORIZON_DAYS, SERIES_KEYS, TARGET, RetailPanel, rows_for_window


MODEL_REPOSITORY = "google/timesfm-3.0-pytorch"
MODEL_WEIGHTS_NAME = "model.safetensors"
# The official Hugging Face checkpoint is about 1.32 GB. A much smaller file
# usually means that a download stopped before the checkpoint finished.
MINIMUM_WEIGHT_BYTES = 1_000_000_000


def checkpoint_is_downloaded(checkpoint_dir: Path) -> bool:
    """Return True only when the model config and full-size weights exist."""
    config = checkpoint_dir / "config.json"
    weights = checkpoint_dir / MODEL_WEIGHTS_NAME
    return (
        config.is_file()
        and weights.is_file()
        and weights.stat().st_size >= MINIMUM_WEIGHT_BYTES
    )


def ensure_checkpoint_downloaded(checkpoint_dir: Path) -> Path:
    """Download TimesFM 3.0 into saved_models if a complete copy is missing."""
    if checkpoint_is_downloaded(checkpoint_dir):
        print(f"Already downloaded: TimesFM 3.0 ({checkpoint_dir})")
        return checkpoint_dir

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "TimesFM 3.0 needs Hugging Face Hub. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading {MODEL_REPOSITORY} to {checkpoint_dir}. "
        "The checkpoint is about 1.32 GB."
    )
    # Hugging Face's progress display tracks large-file download progress.
    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        local_dir=str(checkpoint_dir),
        allow_patterns=["config.json", MODEL_WEIGHTS_NAME, "LICENSE", "README.md"],
    )
    if not checkpoint_is_downloaded(checkpoint_dir):
        raise RuntimeError(
            f"The TimesFM 3.0 checkpoint in {checkpoint_dir} is incomplete. "
            "Rerun the same command to resume the download."
        )
    print("TimesFM 3.0 checkpoint downloaded and verified.")
    return checkpoint_dir


def load_forecaster(
    checkpoint_dir: Path,
    *,
    batch_size: int,
    device: str | None = None,
) -> Any:
    """Load the official PyTorch forecaster from the local checkpoint."""
    if batch_size < 1:
        raise ValueError("TimesFM batch size must be at least 1.")
    if not checkpoint_is_downloaded(checkpoint_dir):
        raise FileNotFoundError(
            f"A complete TimesFM 3.0 checkpoint was not found at {checkpoint_dir}."
        )

    try:
        from timesfm3 import TimesFM3Forecaster
    except ImportError as error:
        raise RuntimeError(
            "TimesFM 3.0 is not installed. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    return TimesFM3Forecaster.from_pretrained(
        str(checkpoint_dir),
        device=device,
        per_core_batch_size=batch_size,
        local_files_only=True,
    )


def _calendar_covariates(
    start_date: pd.Timestamp,
    number_of_context_days: int,
) -> np.ndarray:
    """Create known calendar inputs through the full seven-day forecast.

    TimesFM3 expects future-known covariates to include both context dates and
    forecast dates. Weekday and annual cycles are known without future sales.
    """
    total_days = number_of_context_days + HORIZON_DAYS
    dates = pd.date_range(start=start_date, periods=total_days, freq="D")
    weekday = dates.dayofweek.to_numpy(dtype=np.float32)
    year_position = (dates.dayofyear.to_numpy(dtype=np.float32) - 1) / 365.25
    return np.stack(
        [
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            np.sin(2 * np.pi * year_position),
            np.cos(2 * np.pi * year_position),
        ]
    ).astype(np.float32)


def forecast_window(
    panel: RetailPanel,
    targets: pd.DataFrame,
    origin: pd.Timestamp,
    forecaster: Any,
    hourly_history: Any,
    *,
    batch_size: int,
) -> pd.DataFrame:
    """Forecast the seven days after one origin, then keep observed targets.

    RetailIQ is a sparse panel: an absent date means unknown, not zero. We
    rebuild a regular daily context with NaN for missing dates. TimesFM3 fills
    internal gaps by interpolation, so an observed-date mask is also supplied
    as a past-only covariate. The validated historical hourly summaries,
    past stockout rates, and known calendar cycles add safe context without
    using target-week values.
    """
    if batch_size < 1:
        raise ValueError("TimesFM batch size must be at least 1.")
    if targets.empty:
        return pd.DataFrame()

    origin = pd.Timestamp(origin).normalize()
    context_length = int((origin - panel.start_date).days) + 1
    if context_length <= 0 or context_length > panel.number_of_days:
        raise ValueError("Forecast origin is outside the available training history.")

    # The panel's arrays contain the full training period. Slice them at the
    # origin so no value after the forecast begins can enter the model input.
    histories = panel.sales[:, :context_length]
    stockout_history = panel.stockouts[:, :context_length]
    target_series = pd.MultiIndex.from_frame(targets[SERIES_KEYS])
    target_codes = panel.series_keys.get_indexer(target_series).astype(np.int32)
    requested_codes = np.unique(target_codes[target_codes >= 0])

    # A newly appearing series has no usable history at this origin. Keep it in
    # the score rows with a simple training-only median fallback.
    historical_rows = panel.frame.loc[panel.frame["dt"] <= origin, TARGET]
    global_fallback = float(historical_rows.median()) if len(historical_rows) else 0.0
    forecasts_by_code: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    if len(requested_codes):
        has_history = np.isfinite(histories[requested_codes]).any(axis=1)
        forecast_codes = requested_codes[has_history]
    else:
        forecast_codes = np.array([], dtype=np.int32)

    known_calendar = _calendar_covariates(panel.start_date, context_length)
    for first in tqdm(
        range(0, len(forecast_codes), batch_size),
        desc=f"TimesFM3 {origin.date()} series",
        unit="batch",
        leave=False,
    ):
        code_batch = forecast_codes[first : first + batch_size]
        contexts: list[np.ndarray] = []
        past_covariates: list[np.ndarray] = []
        future_calendar: list[np.ndarray] = []

        for code in code_batch:
            sales = histories[code].copy()
            observed = np.isfinite(sales).astype(np.float32)
            # Missing dates have no stockout observation. Use zero as the
            # numeric placeholder and let the observation mask carry the
            # distinction between "unknown" and a real zero count.
            stockouts = np.nan_to_num(
                stockout_history[code].copy(), nan=0.0
            ) / 16.0

            # The shared hourly cache stores six four-hour sales shares and
            # six stock-status rates for each observed training row. Missing
            # series-dates get zeros only alongside an explicit presence flag.
            row_positions = hourly_history.row_lookup[code, :context_length]
            hourly_present = row_positions >= 0
            hourly_channels = np.zeros(
                (hourly_history.hourly_features.shape[1], context_length),
                dtype=np.float32,
            )
            if hourly_present.any():
                hourly_channels[:, hourly_present] = hourly_history.hourly_features[
                    row_positions[hourly_present]
                ].T
            hourly_presence = hourly_present.astype(np.float32)

            # Both covariate arrays have one row per feature channel and one
            # column per daily time step.
            past_covariates.append(
                np.concatenate(
                    [
                        observed[None, :],
                        stockouts[None, :],
                        hourly_channels,
                        hourly_presence[None, :],
                    ],
                    axis=0,
                ).astype(np.float32, copy=False)
            )
            future_calendar.append(known_calendar)
            contexts.append(sales.astype(np.float32, copy=False))

        outputs = list(
            forecaster.predict_batch(
                contexts=contexts,
                horizon=HORIZON_DAYS,
                past_only_covariates=past_covariates,
                past_future_covariates=future_calendar,
                return_quantiles=True,
                make_positive=True,
                sort_quantiles=True,
                use_symmetric_averaging=False,
                use_znorm=False,
                padding_mode="none",
            )
        )
        if len(outputs) != len(code_batch):
            raise RuntimeError(
                "TimesFM3 returned a different number of forecasts than input series."
            )

        for code, result in zip(code_batch, outputs):
            point = np.asarray(result.forecast, dtype=np.float32).reshape(-1)
            quantiles = np.asarray(result.quantiles, dtype=np.float32)
            if point.size < HORIZON_DAYS or quantiles.shape != (HORIZON_DAYS, 9):
                raise RuntimeError(
                    "TimesFM3 returned an unexpected forecast shape; expected "
                    "seven point forecasts and seven rows of nine quantiles."
                )
            forecasts_by_code[int(code)] = (
                point[:HORIZON_DAYS],
                quantiles[:, 0],
                quantiles[:, -1],
            )

    horizon_days = (pd.to_datetime(targets["dt"]) - origin).dt.days.to_numpy(
        dtype=np.int16
    )
    if ((horizon_days < 1) | (horizon_days > HORIZON_DAYS)).any():
        raise ValueError("Every target date must be 1-7 days after the origin.")

    predictions = np.full(len(targets), global_fallback, dtype=np.float32)
    lower_10 = np.full(len(targets), np.nan, dtype=np.float32)
    upper_90 = np.full(len(targets), np.nan, dtype=np.float32)
    prediction_source = np.full(
        len(targets), "global_median_no_history", dtype=object
    )

    for row_number, (code, horizon_day) in enumerate(zip(target_codes, horizon_days)):
        forecast = forecasts_by_code.get(int(code))
        if forecast is None:
            continue
        offset = int(horizon_day) - 1
        point, quantile_10, quantile_90 = forecast
        if not np.isfinite(point[offset]):
            continue
        predictions[row_number] = max(float(point[offset]), 0.0)
        lower_10[row_number] = quantile_10[offset]
        upper_90[row_number] = quantile_90[offset]
        prediction_source[row_number] = "timesfm3"

    output = targets[[*SERIES_KEYS, "dt", TARGET]].reset_index(drop=True).copy()
    output.rename(columns={TARGET: "actual"}, inplace=True)
    output["prediction"] = predictions
    output["timesfm3_q10"] = lower_10
    output["timesfm3_q90"] = upper_90
    output["prediction_source"] = prediction_source
    output["model"] = "timesfm3"
    output["fold_origin"] = origin.date().isoformat()
    output["horizon_day"] = horizon_days.astype(np.int8)

    # MASE uses the same origin-bounded seasonal scale as the other models.
    scale_by_series = panel.seasonal_naive_scales(origin)
    mase_scale = np.full(len(output), np.nan, dtype=np.float32)
    known_series = target_codes >= 0
    mase_scale[known_series] = scale_by_series[target_codes[known_series]]
    output["mase_scale"] = mase_scale
    return output


def evaluate_timesfm3(
    panel: RetailPanel,
    evaluation: pd.DataFrame,
    origins: list[pd.Timestamp],
    checkpoint_dir: Path,
    hourly_history: Any,
    *,
    batch_size: int = 4,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run matching rolling validation folds and the final held-out week."""
    ensure_checkpoint_downloaded(checkpoint_dir)
    forecaster = load_forecaster(
        checkpoint_dir,
        batch_size=batch_size,
        device=device,
    )

    # The same latest rolling origins are used by all existing models.
    scoring_origins = origins[-2:]
    if not scoring_origins:
        raise ValueError("At least one rolling validation origin is required.")

    validation_parts: list[pd.DataFrame] = []
    for origin in tqdm(scoring_origins, desc="TimesFM3 validation", unit="week"):
        targets = rows_for_window(panel.frame, origin)
        validation_parts.append(
            forecast_window(
                panel,
                targets,
                origin,
                forecaster,
                hourly_history,
                batch_size=batch_size,
            )
        )

    holdout = forecast_window(
        panel,
        evaluation,
        panel.end_date,
        forecaster,
        hourly_history,
        batch_size=batch_size,
    )
    validation = pd.concat(validation_parts, ignore_index=True)
    metadata = {
        "checkpoint_repository": MODEL_REPOSITORY,
        "checkpoint_directory": str(checkpoint_dir),
        "inference_device": str(forecaster.device),
        "per_core_batch_size": batch_size,
        "context": "All daily training history through each forecast origin, up to TimesFM3's context limit.",
        "target_mode": "One univariate sales series per city-store-product combination.",
        "past_only_covariates": [
            "daily observation indicator",
            "daily stockout fraction",
            "six four-hour historical sales shares",
            "six four-hour historical stock-status rates",
            "hourly-profile presence indicator",
        ],
        "known_future_covariates": [
            "weekday sine and cosine",
            "annual cycle sine and cosine",
        ],
        "missing_date_handling": (
            "Missing sales remain NaN in the daily context; TimesFM3 internally "
            "interpolates internal gaps, with an observation-indicator covariate."
        ),
        "point_prediction": "TimesFM3 forecast (median quantile); nonnegative forecast enabled.",
    }
    return validation, holdout, metadata
