"""A leakage-safe LSTM forecaster for RetailIQ's daily sales panel.

The model reads a window of daily history and a shorter window of historical
hourly patterns. It predicts one future daily sale per row, matching the target
and seven-day forecast rows used by the existing models.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from src.data import (
    ID_FEATURES,
    SERIES_KEYS,
    TARGET,
    RetailPanel,
    attach_mase_scale,
    rows_for_window,
)
from src.models.lightgbm_model import FEATURE_COLUMNS
from src.models.neural_common import (
    TabularPreprocessor,
    choose_device,
    seed_everything,
)


DAILY_SEQUENCE_CHANNELS = 5
HOURLY_BINS = 6  # Six four-hour periods preserve a simple day/night sales shape.
HOURLY_SEQUENCE_DAYS = 7
HOURLY_FEATURES_PER_DAY = 2 * HOURLY_BINS
HOURLY_SEQUENCE_CHANNELS = HOURLY_FEATURES_PER_DAY + 1  # Last value is a presence flag.
MAX_DAILY_SEQUENCE_LENGTH = 56
FEATURE_CACHE_VERSION = 1


DEFAULT_PARAMETERS: dict[str, Any] = {
    "sequence_length": 28,
    "daily_hidden_size": 128,
    "hourly_hidden_size": 32,
    "num_layers": 1,
    "bidirectional": False,
    "fusion_hidden_size": 256,
    "activation": "relu",
    "dropout": 0.2,
    "embedding_multiplier": 1.0,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 512,
    "optimizer": "adamw",
}


@dataclass
class LSTMHourlyHistory:
    """Cached hourly summaries and a lookup from series/date to source row."""

    hourly_features: np.ndarray
    row_lookup: np.ndarray
    cache_path: Path


@dataclass
class PreparedLSTMFold:
    """Preprocessed training and validation tensors for one rolling origin."""

    panel: RetailPanel
    origin: pd.Timestamp
    preprocessor: TabularPreprocessor
    train_categories: torch.Tensor
    train_numeric: torch.Tensor
    train_daily_sequence: torch.Tensor
    train_hourly_sequence: torch.Tensor
    train_target: torch.Tensor
    validation_categories: torch.Tensor
    validation_numeric: torch.Tensor
    validation_daily_sequence: torch.Tensor
    validation_hourly_sequence: torch.Tensor
    validation_target: torch.Tensor
    target_rows: pd.DataFrame


@dataclass
class LSTMFoldFit:
    """Fitted network and readable scores from one chronological fold."""

    model: "RetailLSTM"
    preprocessor: TabularPreprocessor
    predictions: pd.DataFrame
    train_mae: float
    train_rmse: float
    best_epoch: int
    learning_curve: pd.DataFrame


class RetailLSTM(nn.Module):
    """Encode daily history, hourly patterns, and known series features."""

    def __init__(
        self,
        category_sizes: list[int],
        embedding_dimensions: list[int],
        numeric_feature_count: int,
        *,
        daily_hidden_size: int,
        hourly_hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        fusion_hidden_size: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(size, width, padding_idx=0)
                for size, width in zip(category_sizes, embedding_dimensions)
            ]
        )
        self.daily_lstm = nn.LSTM(
            input_size=DAILY_SEQUENCE_CHANNELS,
            hidden_size=daily_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.hourly_lstm = nn.LSTM(
            input_size=HOURLY_SEQUENCE_CHANNELS,
            hidden_size=hourly_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        daily_directions = 2 if bidirectional else 1
        combined_size = (
            daily_hidden_size * daily_directions
            + hourly_hidden_size
            + sum(embedding_dimensions)
            + numeric_feature_count
        )
        activation_layer = nn.GELU if activation == "gelu" else nn.ReLU
        self.forecast_head = nn.Sequential(
            nn.Linear(combined_size, fusion_hidden_size),
            nn.LayerNorm(fusion_hidden_size),
            activation_layer(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_size, 1),
        )

    def forward(
        self,
        categories: torch.Tensor,
        numeric: torch.Tensor,
        daily_sequence: torch.Tensor,
        hourly_sequence: torch.Tensor,
    ) -> torch.Tensor:
        """Return one robustly scaled sales forecast per example."""
        _, (daily_hidden, _) = self.daily_lstm(daily_sequence)
        if self.daily_lstm.bidirectional:
            # The last two hidden states represent the two directions.
            daily_summary = torch.cat([daily_hidden[-2], daily_hidden[-1]], dim=1)
        else:
            daily_summary = daily_hidden[-1]

        _, (hourly_hidden, _) = self.hourly_lstm(hourly_sequence)
        hourly_summary = hourly_hidden[-1]
        embedded_ids = [
            embedding(categories[:, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        combined = torch.cat(
            [daily_summary, hourly_summary, numeric, *embedded_ids], dim=1
        )
        return self.forecast_head(combined).squeeze(1)


def load_hourly_history(
    training_path: Path,
    panel: RetailPanel,
    processed_dir: Path,
    *,
    batch_size: int = 100_000,
) -> LSTMHourlyHistory:
    """Summarize nested hourly arrays in batches and cache them under processed/.

    Each day becomes six sales-share values and six stock-status rates, one
    value per four-hour block. All 24 hourly entries contribute to these
    summaries. A row lookup keeps the processed file sparse-row sized instead
    of allocating a dense 22,939-series by calendar-day hourly tensor.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / "lstm_hourly_features_train.npy"
    manifest_path = processed_dir / "lstm_hourly_features_train.json"
    temporary_cache = processed_dir / "lstm_hourly_features_train.tmp.npy"
    manifest_temporary = processed_dir / "lstm_hourly_features_train.tmp.json"
    source_stat = training_path.stat()
    expected_manifest = {
        "version": FEATURE_CACHE_VERSION,
        "source_name": training_path.name,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "rows": len(panel.frame),
        "features_per_row": HOURLY_FEATURES_PER_DAY,
        "aggregation": "six four-hour sales shares plus six stock-status rates",
    }

    if cache_path.exists() and manifest_path.exists():
        try:
            saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cached = np.load(cache_path, mmap_mode="r")
            if saved_manifest == expected_manifest and cached.shape == (
                len(panel.frame),
                HOURLY_FEATURES_PER_DAY,
            ):
                print(f"Using processed hourly history: {cache_path}")
                return LSTMHourlyHistory(
                    cached,
                    _make_row_lookup(panel),
                    cache_path,
                )
        except (OSError, ValueError, json.JSONDecodeError):
            # A missing or incomplete cache is rebuilt from the source parquet.
            pass

    import pyarrow.parquet as parquet

    file = parquet.ParquetFile(training_path)
    row_lookup = _make_row_lookup(panel)
    mapped = np.lib.format.open_memmap(
        temporary_cache,
        mode="w+",
        dtype=np.float32,
        shape=(len(panel.frame), HOURLY_FEATURES_PER_DAY),
    )
    total_batches = (len(panel.frame) + batch_size - 1) // batch_size
    loaded_rows = 0

    for batch in tqdm(
        file.iter_batches(
            batch_size=batch_size,
            columns=[
                *SERIES_KEYS,
                "dt",
                TARGET,
                "stock_hour6_22_cnt",
                "hours_sale",
                "hours_stock_status",
            ],
        ),
        total=total_batches,
        desc="Processing historical hourly patterns",
        unit="batch",
    ):
        sales_list = batch.column(batch.schema.get_field_index("hours_sale"))
        stock_list = batch.column(
            batch.schema.get_field_index("hours_stock_status")
        )
        sales = _as_24_hour_matrix(sales_list, "hours_sale", np.float64)
        stock = _as_24_hour_matrix(stock_list, "hours_stock_status", np.float32)
        if not np.isfinite(sales).all() or (sales < 0).any():
            raise ValueError("Hourly sales must be finite and nonnegative.")
        if not np.isfinite(stock).all() or not np.isin(stock, [0.0, 1.0]).all():
            raise ValueError("Hourly stock status must contain only 0 and 1.")

        # The assessment notebook checked these source relationships. Keep the
        # checks here so a changed parquet file cannot silently misalign inputs.
        daily_sales = batch.column(batch.schema.get_field_index(TARGET)).to_numpy(
            zero_copy_only=False
        )
        if not np.allclose(sales.sum(axis=1), daily_sales, rtol=0.0, atol=1e-6):
            raise ValueError("Hourly sales no longer sum to sale_amount within tolerance.")
        recorded_stockout_count = batch.column(
            batch.schema.get_field_index("stock_hour6_22_cnt")
        ).to_numpy(zero_copy_only=False)
        hourly_stockout_count = stock[:, 6:22].sum(axis=1)
        if not np.array_equal(hourly_stockout_count, recorded_stockout_count):
            raise ValueError(
                "Hourly stock flags do not match stock_hour6_22_cnt for hours 6 through 21."
            )

        # Four-hour sums retain the shape of the day while keeping tensors small.
        sales_blocks = sales.reshape(len(sales), HOURLY_BINS, 4).sum(axis=2)
        daily_total = sales_blocks.sum(axis=1, keepdims=True)
        sales_shares = np.divide(
            sales_blocks,
            daily_total,
            out=np.zeros_like(sales_blocks, dtype=np.float32),
            where=daily_total > 0,
        )
        stock_rates = stock.reshape(len(stock), HOURLY_BINS, 4).mean(axis=2)
        block_features = np.concatenate([sales_shares, stock_rates], axis=1)

        row_keys = batch.select(SERIES_KEYS).to_pandas()
        codes = panel.series_keys.get_indexer(
            pd.MultiIndex.from_frame(row_keys)
        ).astype(np.int32)
        dates = pd.to_datetime(batch.column(batch.schema.get_field_index("dt")).to_pandas())
        days = (dates - panel.start_date).dt.days.to_numpy(dtype=np.int32)
        if (codes < 0).any() or ((days < 0) | (days >= panel.number_of_days)).any():
            raise ValueError("An hourly source row does not match the training panel.")
        positions = row_lookup[codes, days]
        if (positions < 0).any():
            raise ValueError("Could not align an hourly row to the daily training panel.")
        mapped[positions] = block_features
        loaded_rows += len(batch)

    if loaded_rows != len(panel.frame):
        raise ValueError(
            f"Processed {loaded_rows:,} hourly rows but the training panel has "
            f"{len(panel.frame):,} rows."
        )

    mapped.flush()
    del mapped
    os.replace(temporary_cache, cache_path)
    manifest_temporary.write_text(
        json.dumps(expected_manifest, indent=2), encoding="utf-8"
    )
    os.replace(manifest_temporary, manifest_path)
    cached = np.load(cache_path, mmap_mode="r")
    return LSTMHourlyHistory(cached, row_lookup, cache_path)


def _as_24_hour_matrix(array: Any, column_name: str, dtype: Any) -> np.ndarray:
    """Validate a Parquet list column and return its values as 24 columns."""
    if array.null_count or array.values.null_count:
        raise ValueError(f"{column_name} contains a missing hourly value.")
    lengths = np.diff(array.offsets.to_numpy(zero_copy_only=False))
    if not np.all(lengths == 24):
        raise ValueError(f"Every {column_name} entry must have exactly 24 values.")
    values = array.values.to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    return values.reshape(len(array), 24)


def _make_row_lookup(panel: RetailPanel) -> np.ndarray:
    """Map each observed series/date pair to its row in panel.frame."""
    lookup = np.full(panel.sales.shape, -1, dtype=np.int32)
    positions = np.arange(len(panel.frame), dtype=np.int32)
    lookup[panel.series_code, panel.day_index] = positions
    return lookup


def _codes_and_origin_days(
    panel: RetailPanel,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve series and last-known dates for each supervised example."""
    keys = pd.MultiIndex.from_frame(features[SERIES_KEYS])
    series_codes = panel.series_keys.get_indexer(keys).astype(np.int32)
    if (series_codes < 0).any():
        raise ValueError("A sequence example has a series without training history.")
    target_days = (
        pd.to_datetime(features["dt"]).dt.normalize() - panel.start_date
    ).dt.days.to_numpy(dtype=np.int32)
    horizons = features["horizon_day"].to_numpy(dtype=np.int32)
    origin_days = target_days - horizons
    # The earliest training rows can describe a forecast snapshot before the
    # first dataset date. Those examples are valid but have an empty history.
    if (origin_days >= panel.number_of_days).any():
        raise ValueError("A sequence example's forecast origin is after training history.")
    return series_codes, origin_days


def _daily_sequences(
    panel: RetailPanel,
    features: pd.DataFrame,
    sequence_length: int,
    target_center: float,
    target_scale: float,
) -> np.ndarray:
    """Build daily history with a mask for missing dates; gaps stay unknown.

    The five channels are scaled sales, observed-row flag, daytime stockout
    fraction, and the calendar weekday sine/cosine. Missing sales are encoded
    as zero only alongside a zero observation flag, so zero is not confused
    with an actual zero-sale observation.
    """
    if sequence_length < 1:
        raise ValueError("The daily sequence length must be at least one day.")
    series_codes, origin_days = _codes_and_origin_days(panel, features)
    offsets = np.arange(sequence_length - 1, -1, -1, dtype=np.int32)
    day_indices = origin_days[:, None] - offsets[None, :]
    valid_calendar = (day_indices >= 0) & (day_indices < panel.number_of_days)
    safe_days = np.clip(day_indices, 0, panel.number_of_days - 1)
    series_grid = np.broadcast_to(series_codes[:, None], safe_days.shape)

    daily_sales = panel.sales[series_grid, safe_days]
    observed = np.isfinite(daily_sales) & valid_calendar
    scale = max(float(target_scale), 1e-8)
    scaled_sales = np.where(
        observed,
        np.clip((daily_sales - target_center) / scale, -15.0, 15.0),
        0.0,
    )
    stockouts = panel.stockouts[series_grid, safe_days]
    stockout_fraction = np.where(
        observed & np.isfinite(stockouts), stockouts / 16.0, 0.0
    )

    weekdays = (panel.start_date.dayofweek + day_indices) % 7
    weekday_angle = 2.0 * np.pi * weekdays / 7.0
    weekday_sin = np.where(valid_calendar, np.sin(weekday_angle), 0.0)
    weekday_cos = np.where(valid_calendar, np.cos(weekday_angle), 0.0)
    return np.stack(
        [
            scaled_sales,
            observed.astype(np.float32),
            stockout_fraction,
            weekday_sin,
            weekday_cos,
        ],
        axis=2,
    ).astype(np.float32, copy=False)


def _hourly_sequences(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    features: pd.DataFrame,
    *,
    number_of_days: int = HOURLY_SEQUENCE_DAYS,
) -> np.ndarray:
    """Build a past-only sequence from four-hour sales/availability patterns."""
    series_codes, origin_days = _codes_and_origin_days(panel, features)
    offsets = np.arange(number_of_days - 1, -1, -1, dtype=np.int32)
    day_indices = origin_days[:, None] - offsets[None, :]
    valid_calendar = (day_indices >= 0) & (day_indices < panel.number_of_days)
    safe_days = np.clip(day_indices, 0, panel.number_of_days - 1)
    series_grid = np.broadcast_to(series_codes[:, None], safe_days.shape)
    row_positions = history.row_lookup[series_grid, safe_days]
    observed = valid_calendar & (row_positions >= 0)

    values = np.zeros(
        (len(features), number_of_days, HOURLY_SEQUENCE_CHANNELS),
        dtype=np.float32,
    )
    # Assign one day at a time to avoid making a second, huge copy of all rows.
    for step in range(number_of_days):
        present = observed[:, step]
        if present.any():
            values[present, step, :HOURLY_FEATURES_PER_DAY] = history.hourly_features[
                row_positions[present, step]
            ]
            values[present, step, -1] = 1.0
    return values


def _prepare_model_inputs(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    features: pd.DataFrame,
    targets: pd.Series,
    available_ids: pd.DataFrame,
    max_sequence_length: int,
) -> tuple[
    TabularPreprocessor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fit fold-local encodings/scales and construct the model's input tensors."""
    preprocessor = TabularPreprocessor.fit(features, targets, available_ids)
    categories, numeric = preprocessor.transform(features)
    daily = _daily_sequences(
        panel,
        features,
        max_sequence_length,
        preprocessor.target_center,
        preprocessor.target_scale,
    )
    hourly = _hourly_sequences(panel, history, features)
    scaled_target = preprocessor.scaled_target(targets)
    return (
        preprocessor,
        torch.from_numpy(categories),
        torch.from_numpy(numeric),
        torch.from_numpy(daily),
        torch.from_numpy(hourly),
        torch.from_numpy(scaled_target),
    )


def prepare_validation_fold(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    origin: pd.Timestamp,
    *,
    max_train_rows: int,
    random_state: int,
    max_sequence_length: int = MAX_DAILY_SEQUENCE_LENGTH,
) -> PreparedLSTMFold:
    """Create one chronological fold using only data available at its origin."""
    train_features, train_target = panel.training_examples(
        cutoff=origin,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    target_rows = rows_for_window(panel.frame, origin)
    validation_features, validation_target = panel.forecast_examples(
        target_rows, origin
    )
    available_ids = panel.frame.loc[
        panel.frame["dt"] <= origin.normalize(), ID_FEATURES
    ]

    train_inputs = _prepare_model_inputs(
        panel,
        history,
        train_features,
        train_target,
        available_ids,
        max_sequence_length,
    )
    preprocessor = train_inputs[0]
    validation_inputs = _prepare_model_inputs_with_preprocessor(
        panel,
        history,
        validation_features,
        validation_target,
        preprocessor,
        max_sequence_length,
    )

    return PreparedLSTMFold(
        panel=panel,
        origin=origin,
        preprocessor=preprocessor,
        train_categories=train_inputs[1],
        train_numeric=train_inputs[2],
        train_daily_sequence=train_inputs[3],
        train_hourly_sequence=train_inputs[4],
        train_target=train_inputs[5],
        validation_categories=validation_inputs[0],
        validation_numeric=validation_inputs[1],
        validation_daily_sequence=validation_inputs[2],
        validation_hourly_sequence=validation_inputs[3],
        validation_target=validation_inputs[4],
        target_rows=target_rows.reset_index(drop=True),
    )


def _prepare_model_inputs_with_preprocessor(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    features: pd.DataFrame,
    targets: pd.Series,
    preprocessor: TabularPreprocessor,
    max_sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform validation inputs without fitting anything on validation data."""
    categories, numeric = preprocessor.transform(features)
    daily = _daily_sequences(
        panel,
        features,
        max_sequence_length,
        preprocessor.target_center,
        preprocessor.target_scale,
    )
    hourly = _hourly_sequences(panel, history, features)
    scaled_target = preprocessor.scaled_target(targets)
    return (
        torch.from_numpy(categories),
        torch.from_numpy(numeric),
        torch.from_numpy(daily),
        torch.from_numpy(hourly),
        torch.from_numpy(scaled_target),
    )


def _new_model(
    preprocessor: TabularPreprocessor,
    parameters: dict[str, Any],
) -> RetailLSTM:
    """Build an LSTM using category counts learned from the training fold."""
    return RetailLSTM(
        category_sizes=[
            len(preprocessor.category_values[column]) + 1
            for column in preprocessor.categorical_columns
        ],
        embedding_dimensions=preprocessor.embedding_dimensions(
            float(parameters["embedding_multiplier"])
        ),
        numeric_feature_count=2 * len(preprocessor.numeric_columns),
        daily_hidden_size=int(parameters["daily_hidden_size"]),
        hourly_hidden_size=int(parameters["hourly_hidden_size"]),
        num_layers=int(parameters["num_layers"]),
        bidirectional=bool(parameters["bidirectional"]),
        fusion_hidden_size=int(parameters["fusion_hidden_size"]),
        activation=str(parameters["activation"]),
        dropout=float(parameters["dropout"]),
    )


def _predict_scaled(
    model: RetailLSTM,
    categories: torch.Tensor,
    numeric: torch.Tensor,
    daily_sequence: torch.Tensor,
    hourly_sequence: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int,
    sequence_length: int,
) -> np.ndarray:
    """Run predictions in chunks so validation data does not fill the GPU."""
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(categories), batch_size):
            stop = min(start + batch_size, len(categories))
            prediction = model(
                categories[start:stop].to(device),
                numeric[start:stop].to(device),
                daily_sequence[start:stop, -sequence_length:, :].to(device),
                hourly_sequence[start:stop].to(device),
            )
            predictions.append(prediction.detach().cpu().numpy())
    return np.concatenate(predictions).astype(np.float32, copy=False)


def _evaluate(
    model: RetailLSTM,
    categories: torch.Tensor,
    numeric: torch.Tensor,
    daily_sequence: torch.Tensor,
    hourly_sequence: torch.Tensor,
    target: torch.Tensor,
    preprocessor: TabularPreprocessor,
    device: torch.device,
    *,
    batch_size: int,
    sequence_length: int,
) -> tuple[float, float]:
    """Measure clipped forecasts in normalized-sales MAE and RMSE units."""
    scaled_prediction = _predict_scaled(
        model,
        categories,
        numeric,
        daily_sequence,
        hourly_sequence,
        device,
        batch_size=batch_size,
        sequence_length=sequence_length,
    )
    prediction = np.maximum(preprocessor.restore_target(scaled_prediction), 0.0)
    actual = (
        target.numpy() * preprocessor.target_scale + preprocessor.target_center
    )
    error = prediction - actual
    return float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2)))


def _make_optimizer(model: RetailLSTM, parameters: dict[str, Any]) -> Any:
    """Create Adam or AdamW from the settings selected by the user or Optuna."""
    optimizer_type = (
        torch.optim.AdamW
        if str(parameters["optimizer"]).lower() == "adamw"
        else torch.optim.Adam
    )
    return optimizer_type(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )


def _train_epoch(
    model: RetailLSTM,
    batches: DataLoader,
    optimizer: Any,
    *,
    device: torch.device,
    target_scale: float,
    target_center: float,
    sequence_length: int,
) -> float:
    """Train once over the fold and return the epoch's original-scale MAE."""
    model.train()
    absolute_error = 0.0
    row_count = 0
    pin_memory = device.type == "cuda"
    for categories, numeric, daily, hourly, target in batches:
        categories = categories.to(device, non_blocking=pin_memory)
        numeric = numeric.to(device, non_blocking=pin_memory)
        daily = daily[:, -sequence_length:, :].to(device, non_blocking=pin_memory)
        hourly = hourly.to(device, non_blocking=pin_memory)
        target = target.to(device, non_blocking=pin_memory)

        optimizer.zero_grad(set_to_none=True)
        prediction = model(categories, numeric, daily, hourly)
        loss = nn.functional.l1_loss(prediction, target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # tqdm reports familiar MAE in the same units as the scorecard.
        forecast = (
            prediction.detach() * target_scale + target_center
        ).clamp_min(0.0)
        actual = target * target_scale + target_center
        absolute_error += torch.abs(forecast - actual).sum().item()
        row_count += len(target)
    return absolute_error / max(row_count, 1)


def _training_loader(
    categories: torch.Tensor,
    numeric: torch.Tensor,
    daily: torch.Tensor,
    hourly: torch.Tensor,
    target: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> DataLoader:
    """Build a reproducibly shuffled loader over CPU-resident tensors."""
    return DataLoader(
        TensorDataset(categories, numeric, daily, hourly, target),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )


def fit_prepared_fold(
    prepared: PreparedLSTMFold,
    parameters: dict[str, Any] | None = None,
    *,
    max_epochs: int = 40,
    patience: int = 8,
    random_state: int = 42,
    model_name: str = "lstm",
    show_progress: bool = False,
) -> LSTMFoldFit:
    """Fit one fold and stop when later-week MAE stops improving."""
    chosen = {**DEFAULT_PARAMETERS, **(parameters or {})}
    sequence_length = int(chosen["sequence_length"])
    if sequence_length > prepared.train_daily_sequence.shape[1]:
        raise ValueError("The prepared daily history is shorter than this trial needs.")
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive integers.")

    seed_everything(random_state)
    device = choose_device()
    model = _new_model(prepared.preprocessor, chosen).to(device)
    optimizer = _make_optimizer(model, chosen)
    training_batches = _training_loader(
        prepared.train_categories,
        prepared.train_numeric,
        prepared.train_daily_sequence,
        prepared.train_hourly_sequence,
        prepared.train_target,
        batch_size=int(chosen["batch_size"]),
        seed=random_state,
        device=device,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )

    best_validation_mae = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_train_mae = float("nan")
    stale_epochs = 0
    curve_rows: list[dict[str, Any]] = []
    epoch_bar = tqdm(
        range(1, max_epochs + 1),
        desc=f"{model_name} {prepared.origin.date()}",
        unit="epoch",
        leave=False,
        disable=not show_progress,
    )

    for epoch in epoch_bar:
        train_mae = _train_epoch(
            model,
            training_batches,
            optimizer,
            device=device,
            target_scale=prepared.preprocessor.target_scale,
            target_center=prepared.preprocessor.target_center,
            sequence_length=sequence_length,
        )
        validation_mae, _ = _evaluate(
            model,
            prepared.validation_categories,
            prepared.validation_numeric,
            prepared.validation_daily_sequence,
            prepared.validation_hourly_sequence,
            prepared.validation_target,
            prepared.preprocessor,
            device,
            batch_size=max(int(chosen["batch_size"]), 2048),
            sequence_length=sequence_length,
        )
        scheduler.step(validation_mae)
        fold_name = prepared.origin.date().isoformat()
        curve_rows.extend(
            [
                {"fold": fold_name, "iteration": epoch, "split": "training", "loss": train_mae},
                {"fold": fold_name, "iteration": epoch, "split": "validation", "loss": validation_mae},
            ]
        )

        if validation_mae < best_validation_mae - 1e-6:
            best_validation_mae = validation_mae
            best_train_mae = train_mae
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        epoch_bar.set_postfix(
            train_mae=f"{train_mae:.3f}",
            val_mae=f"{validation_mae:.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )
        if stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("LSTM training did not save a validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    train_mae, train_rmse = _evaluate(
        model,
        prepared.train_categories,
        prepared.train_numeric,
        prepared.train_daily_sequence,
        prepared.train_hourly_sequence,
        prepared.train_target,
        prepared.preprocessor,
        device,
        batch_size=max(int(chosen["batch_size"]), 2048),
        sequence_length=sequence_length,
    )
    validation_predictions = _predict_scaled(
        model,
        prepared.validation_categories,
        prepared.validation_numeric,
        prepared.validation_daily_sequence,
        prepared.validation_hourly_sequence,
        device,
        batch_size=max(int(chosen["batch_size"]), 2048),
        sequence_length=sequence_length,
    )
    output = prepared.target_rows[
        [*SERIES_KEYS, "dt", TARGET]
    ].copy().rename(columns={TARGET: "actual"})
    output["prediction"] = np.maximum(
        prepared.preprocessor.restore_target(validation_predictions), 0.0
    )
    output["model"] = model_name
    output["fold_origin"] = prepared.origin.date().isoformat()
    output["horizon_day"] = (output["dt"] - prepared.origin).dt.days.astype(np.int8)
    output["observed_daily_history_days"] = prepared.validation_daily_sequence[
        :, -sequence_length:, 1
    ].sum(dim=1).numpy()
    output["observed_hourly_profile_days"] = prepared.validation_hourly_sequence[
        :, :, -1
    ].sum(dim=1).numpy()
    output = attach_mase_scale(prepared.panel, output, prepared.origin)

    return LSTMFoldFit(
        model=model,
        preprocessor=prepared.preprocessor,
        predictions=output,
        train_mae=train_mae if np.isfinite(train_mae) else best_train_mae,
        train_rmse=train_rmse,
        best_epoch=best_epoch,
        learning_curve=pd.DataFrame(curve_rows),
    )


def fit_validation_fold(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    origin: pd.Timestamp,
    parameters: dict[str, Any] | None = None,
    *,
    max_train_rows: int = 1_000_000,
    max_epochs: int = 40,
    patience: int = 8,
    random_state: int = 42,
    model_name: str = "lstm",
    show_progress: bool = False,
) -> LSTMFoldFit:
    """Prepare and fit one fold using the selected daily sequence length."""
    chosen = {**DEFAULT_PARAMETERS, **(parameters or {})}
    prepared = prepare_validation_fold(
        panel,
        history,
        origin,
        max_train_rows=max_train_rows,
        random_state=random_state,
        max_sequence_length=int(chosen["sequence_length"]),
    )
    return fit_prepared_fold(
        prepared,
        chosen,
        max_epochs=max_epochs,
        patience=patience,
        random_state=random_state,
        model_name=model_name,
        show_progress=show_progress,
    )


def fit_final_model(
    panel: RetailPanel,
    history: LSTMHourlyHistory,
    evaluation: pd.DataFrame,
    parameters: dict[str, Any] | None = None,
    *,
    epochs: int,
    max_train_rows: int = 1_000_000,
    random_state: int = 42,
    model_name: str = "lstm",
    show_progress: bool = False,
) -> tuple[RetailLSTM, TabularPreprocessor, pd.DataFrame, pd.DataFrame]:
    """Refit on training.parquet and score eval.parquet once at the end."""
    chosen = {**DEFAULT_PARAMETERS, **(parameters or {})}
    if epochs < 1:
        raise ValueError("The final training epoch count must be at least one.")
    sequence_length = int(chosen["sequence_length"])
    train_features, train_target = panel.training_examples(
        cutoff=panel.end_date,
        max_rows=max_train_rows,
        random_state=random_state,
    )
    available_ids = panel.frame[ID_FEATURES]
    train_inputs = _prepare_model_inputs(
        panel,
        history,
        train_features,
        train_target,
        available_ids,
        sequence_length,
    )
    preprocessor = train_inputs[0]

    holdout_features, holdout_target = panel.forecast_examples(
        evaluation.reset_index(drop=True), panel.end_date
    )
    holdout_inputs = _prepare_model_inputs_with_preprocessor(
        panel,
        history,
        holdout_features,
        holdout_target,
        preprocessor,
        sequence_length,
    )

    seed_everything(random_state)
    device = choose_device()
    model = _new_model(preprocessor, chosen).to(device)
    optimizer = _make_optimizer(model, chosen)
    training_batches = _training_loader(
        train_inputs[1],
        train_inputs[2],
        train_inputs[3],
        train_inputs[4],
        train_inputs[5],
        batch_size=int(chosen["batch_size"]),
        seed=random_state,
        device=device,
    )
    curve_rows: list[dict[str, Any]] = []
    epoch_bar = tqdm(
        range(1, epochs + 1),
        desc=f"{model_name} final fit",
        unit="epoch",
        leave=False,
        disable=not show_progress,
    )
    for epoch in epoch_bar:
        train_mae = _train_epoch(
            model,
            training_batches,
            optimizer,
            device=device,
            target_scale=preprocessor.target_scale,
            target_center=preprocessor.target_center,
            sequence_length=sequence_length,
        )
        curve_rows.append(
            {
                "fold": "final_training",
                "iteration": epoch,
                "split": "training",
                "loss": train_mae,
            }
        )
        epoch_bar.set_postfix(train_mae=f"{train_mae:.3f}")

    holdout_scaled = _predict_scaled(
        model,
        holdout_inputs[0],
        holdout_inputs[1],
        holdout_inputs[2],
        holdout_inputs[3],
        device,
        batch_size=max(int(chosen["batch_size"]), 2048),
        sequence_length=sequence_length,
    )
    predictions = evaluation[
        [*SERIES_KEYS, "dt", TARGET]
    ].copy().reset_index(drop=True)
    predictions = predictions.rename(columns={TARGET: "actual"})
    predictions["prediction"] = np.maximum(
        preprocessor.restore_target(holdout_scaled), 0.0
    )
    predictions["model"] = model_name
    predictions["fold_origin"] = panel.end_date.date().isoformat()
    predictions["horizon_day"] = (
        predictions["dt"] - panel.end_date
    ).dt.days.astype(np.int8)
    predictions["observed_daily_history_days"] = holdout_inputs[2][
        :, -sequence_length:, 1
    ].sum(dim=1).numpy()
    predictions["observed_hourly_profile_days"] = holdout_inputs[3][
        :, :, -1
    ].sum(dim=1).numpy()
    predictions = attach_mase_scale(panel, predictions, panel.end_date)
    return model, preprocessor, predictions, pd.DataFrame(curve_rows)


def save_artifact(
    name: str,
    model: RetailLSTM,
    preprocessor: TabularPreprocessor,
    parameters: dict[str, Any],
    *,
    epochs: int,
    seed: int,
    hourly_cache_path: Path,
) -> Path:
    """Save weights and preprocessing details in saved_models/ for reuse."""
    output_dir = Path("saved_models")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.pt"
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
        "daily_sequence_channels": [
            "scaled_sales",
            "observed_row",
            "stockout_fraction",
            "weekday_sin",
            "weekday_cos",
        ],
        "hourly_sequence_channels": [
            *[f"sales_share_{block}_four_hour" for block in range(1, HOURLY_BINS + 1)],
            *[f"stock_rate_{block}_four_hour" for block in range(1, HOURLY_BINS + 1)],
            "observed_hourly_row",
        ],
        "hourly_cache": str(hourly_cache_path),
        "hourly_cache_note": (
            "Historical hourly values only; six four-hour sales shares and "
            "six stock-status rates per observed day."
        ),
        "feature_columns": list(FEATURE_COLUMNS),
    }
    torch.save(checkpoint, path)
    return path

