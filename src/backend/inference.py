"""Replay final checkpoints with the training project's original feature code."""

from functools import lru_cache
from importlib.util import find_spec
import os
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.data import ID_FEATURES, SERIES_KEYS, TARGET, RetailPanel, load_dataset
from . import results
from .config import PROJECT

TRAIN = PROJECT / "datasets/raw/train.parquet"
EVALUATION = TRAIN.with_name("eval.parquet")
WEIGHTS = PROJECT / "saved_models"
BASELINES = {"last_observed", "prior_week_mean", "seasonal_naive_7d"}
# A single process owns the pipeline's cache builder and ML runtime.
LOCK = RLock()


def inference_device():
    """Use CUDA for PyTorch-backed inference when this runtime exposes a GPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_device(model):
    """Report the selected runtime device for a registered model."""
    if model in BASELINES or model.startswith("lightgbm"):
        return "cpu"
    return inference_device().type


def artifact(model):
    """Resolve a registered model to its training-pipeline artifact."""
    results.model_dir(model)
    if model in BASELINES:
        return None
    if model == "timesfm3":
        return WEIGHTS / "timesfm3"
    return WEIGHTS / (model + (".joblib" if model.startswith("lightgbm") else ".pt"))


def availability(model):
    """Explain the first missing prerequisite without loading a large model."""
    path = artifact(model)
    reason = ""
    if not TRAIN.is_file():
        reason = "Connect the project containing datasets/raw/train.parquet."
    elif path is not None and not path.exists():
        reason = f"Missing saved_models/{path.name} in the connected project."
    elif model == "timesfm3" and not (
        (path / "config.json").is_file()
        and (path / "model.safetensors").is_file()
        and (path / "model.safetensors").stat().st_size >= 1_000_000_000
    ):
        reason = "The saved TimesFM3 checkpoint is incomplete; download or resume it before forecasting."
    else:
        required = [] if model in BASELINES else ["seaborn", "matplotlib"]
        if model.startswith("lightgbm"):
            required += ["joblib", "lightgbm"]
        elif model not in BASELINES:
            required += ["torch", "tqdm"]
        if model == "timesfm3":
            required.append("timesfm3")
        missing = [name for name in required if find_spec(name) is None]
        if missing:
            reason = (
                "Install inference dependencies in the API environment: "
                + ", ".join(missing)
            )
    return {
        "ready": not reason,
        "reason": reason,
        "training_data": TRAIN.is_file(),
        "inference_device": model_device(model),
        "supports_training_fit": model not in BASELINES and model != "timesfm3",
        "artifact": f"saved_models/{path.name}"
        if path
        else f"src/models/baselines.py · {model}",
    }


@lru_cache(maxsize=1)
def panel():
    """Load the original scalar training panel once per API process."""
    return RetailPanel(load_dataset(TRAIN))


@lru_cache(maxsize=1)
def hourly():
    """Reuse the pipeline's checked past-only hourly summaries."""
    from src.models.lstm_model import load_hourly_history

    cache = Path(os.getenv("RETAILIQ_CACHE", "state/hourly"))
    return load_hourly_history(TRAIN, panel(), cache)


@lru_cache(maxsize=2)
def checkpoint(model):
    """Restore a checkpoint on the best available supported inference device."""
    path = artifact(model)
    if model.startswith("lightgbm"):
        import joblib

        return joblib.load(path)
    device = inference_device()
    if model == "timesfm3":
        from src.models.timesfm3_model import load_forecaster

        return load_forecaster(path, batch_size=4, device=device.type)
    import torch
    from src.models import lstm_model, mlp_model
    from src.models.neural_common import TabularPreprocessor

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["model_name"] != model or saved["format_version"] != 1:
        raise ValueError("Checkpoint name or format does not match this model.")
    module = lstm_model if model.startswith("lstm") else mlp_model
    prep = TabularPreprocessor.from_dict(saved["preprocessor"])
    params = saved["parameters"]
    net = module._new_model(prep, params)
    net.load_state_dict(saved["model_state_dict"])
    return module, prep, params, net.to(device).eval()


def predict_features(model, rows, horizons):
    """Apply one tabular or neural checkpoint to origin-safe historical features."""
    features = panel().make_features(rows, horizons)
    if model.startswith("lightgbm"):
        from src.models.lightgbm_model import to_model_matrix

        saved = checkpoint(model)
        matrix = to_model_matrix(features, saved["categories"])
        pred = saved["model"].predict(matrix[saved["feature_columns"]])
    else:
        import torch

        module, prep, params, net = checkpoint(model)
        categories, numeric = prep.transform(features)
        tensors = [torch.from_numpy(categories), torch.from_numpy(numeric)]
        options = {"batch_size": 1024}
        if model.startswith("lstm"):
            length = int(params["sequence_length"])
            daily = module._daily_sequences(
                panel(), features, length, prep.target_center, prep.target_scale
            )
            intraday = module._hourly_sequences(panel(), hourly(), features)
            tensors.extend([torch.from_numpy(daily), torch.from_numpy(intraday)])
            options["sequence_length"] = length
        scaled = module._predict_scaled(net, *tensors, inference_device(), **options)
        pred = prep.restore_target(scaled)
    values = np.maximum(pred, 0)
    if not np.isfinite(values).all():
        raise ValueError("The checkpoint produced a non-finite prediction.")
    return values


def scoped_history(city=None, store=None, product=None):
    """Select the observed training records that define the forecast population."""
    frame = panel().frame
    for name, value in zip(SERIES_KEYS, [city, store, product]):
        if value is not None:
            frame = frame.loc[frame[name] == value]
    if frame.empty:
        raise HTTPException(404, "No training series matches these identifiers.")
    return frame


def run(query):
    """Compute a direct forecast for the configured horizon after the cutoff."""
    status = availability(query.model)
    if not status["ready"]:
        raise HTTPException(409, status["reason"])
    with LOCK:
        try:
            return _run(query, status)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            raise HTTPException(422, f"Could not run the local model: {exc}") from exc


def _run(query, status):
    origin = panel().end_date
    horizon = results.horizon_days(query.model)
    first, last = pd.Timestamp(query.start), pd.Timestamp(query.end)
    if first <= origin or last > origin + pd.Timedelta(days=horizon):
        raise HTTPException(
            422,
            f"This final model can forecast {origin.date() + pd.Timedelta(days=1)} through {origin.date() + pd.Timedelta(days=horizon)} from the connected training history.",
        )
    history = scoped_history(query.city, query.store, query.product)
    # The target roster is defined by known history. Do not use future eval rows to select products.
    roster = history.sort_values("dt").drop_duplicates(SERIES_KEYS, keep="last")[
        ID_FEATURES
    ]
    targets = roster.merge(
        pd.DataFrame({"dt": pd.date_range(first, last)}), how="cross"
    )
    targets[TARGET] = np.nan
    model = query.model
    if model in BASELINES:
        from src.models.baselines import forecast_baselines

        forecasts = forecast_baselines(panel(), targets, origin)
        targets = forecasts.loc[forecasts.model == model].copy()
    elif model == "timesfm3":
        from src.models.timesfm3_model import forecast_window

        targets = forecast_window(
            panel(), targets, origin, checkpoint(model), hourly(), batch_size=4
        )
    else:
        # Construct batches before allocating the neural sequence tensors.
        batches = []
        for start in range(0, len(targets), 2048):
            chunk = targets.iloc[start : start + 2048]
            batches.append(predict_features(model, chunk, (chunk.dt - origin).dt.days))
        targets["prediction"] = np.concatenate(batches)
    daily = targets.groupby("dt", as_index=False).agg(
        prediction=("prediction", "sum"), series_count=("prediction", "count")
    )
    sources = [status["artifact"], "datasets/raw/train.parquet"]
    eval_path = TRAIN.with_name("eval.parquet")
    if eval_path.is_file():
        # Join labels only AFTER inference. A total is comparable only when
        # every forecasted series in that day's roster has an observed value.
        actuals = pd.read_parquet(eval_path, columns=[*SERIES_KEYS, "dt", TARGET])
        actuals["dt"] = pd.to_datetime(actuals.dt)
        joined = targets[[*SERIES_KEYS, "dt"]].merge(
            actuals, how="left", on=[*SERIES_KEYS, "dt"], validate="one_to_one"
        )
        actual = joined.groupby("dt")[TARGET].agg(["sum", "count"])
        daily["actual"] = daily.dt.map(actual["sum"]).where(
            daily.dt.map(actual["count"]) == daily.series_count
        )
        daily["observed_series"] = daily.dt.map(actual["count"])
        sources.append("datasets/raw/eval.parquet · observed sales")
    daily["dt"] = daily.dt.dt.strftime("%Y-%m-%d")
    return {
        "query": query.model_dump(mode="json"),
        "mode": "computed",
        "origin": str(origin.date()),
        "population": "All matching series observed in training, using their latest known product metadata.",
        "sources": sources,
        "daily": results.records(daily),
        "prediction_total": float(daily.prediction.sum()),
        "forecast_rows": len(targets),
        "requested_days": len(daily),
    }


def timeline(model, city, store, product, fitted=False):
    """Join observed history to archived evaluation predictions by exact target date."""
    results.model_dir(model)
    series = {}
    for split in results.SPLITS:
        frame = results.predictions(model, split)
        rows = frame[
            (frame.city_id == city)
            & (frame.store_id == store)
            & (frame.product_id == product)
        ]
        for row in rows.itertuples():
            series[row.dt] = {"actual": row.actual, split: row.prediction}
    if TRAIN.is_file():
        filters = [
            (name, "=", val) for name, val in zip(SERIES_KEYS, [city, store, product])
        ]
        hist = pd.read_parquet(TRAIN, columns=["dt", TARGET], filters=filters)
        for dt, value in hist.itertuples(index=False, name=None):
            series.setdefault(str(pd.Timestamp(dt).date()), {})["actual"] = value
    if fitted:
        status = availability(model)
        if not status["ready"] or model in BASELINES or model == "timesfm3":
            raise HTTPException(
                409,
                status["reason"]
                or "Training fits apply to locally trained regressors.",
            )
        with LOCK:
            history = scoped_history(city, store, product)
            if not history.empty:
                try:
                    fits = predict_features(model, history, history.dt.dt.dayofweek + 1)
                except (
                    ValueError,
                    KeyError,
                    ImportError,
                    OSError,
                    RuntimeError,
                ) as exc:
                    raise HTTPException(
                        422, f"Training fit unavailable: {exc}"
                    ) from exc
                for dt, value in zip(history.dt, fits):
                    series[str(dt.date())]["fitted"] = float(value)
    if not series:
        raise HTTPException(404, "No history available for this series.")
    frame = pd.DataFrame.from_dict(series, orient="index").sort_index()
    # Keep a predictable response shape even when this series was never scored
    # in one of the saved evaluation periods.
    for field in ("actual", "fitted", "validation", "holdout"):
        if field not in frame:
            frame[field] = np.nan
    frame = frame.reindex(
        pd.date_range(frame.index.min(), frame.index.max()).strftime("%Y-%m-%d")
    )
    frame.index.name = "dt"
    return {
        "training_data": TRAIN.is_file(),
        "rows": results.records(frame.reset_index()),
    }


@lru_cache(maxsize=1)
def cutoff():
    """Read date statistics cheaply, falling back to only the date column."""
    if not TRAIN.is_file():
        return None
    import pyarrow.parquet as pq

    file = pq.ParquetFile(TRAIN)
    col = file.schema.names.index("dt")
    days = []
    for i in range(file.num_row_groups):
        stats = file.metadata.row_group(i).column(col).statistics
        if stats is None or not stats.has_min_max:
            return str(
                pd.to_datetime(file.read(columns=["dt"]).to_pandas().dt).max().date()
            )
        value = stats.max
        days.append(pd.Timestamp(value.decode() if isinstance(value, bytes) else value))
    return str(max(days).date()) if days else None


@lru_cache(maxsize=2)
def series_catalog(source="training"):
    """List series that have at least one recorded actual in the chosen file."""
    import pyarrow.parquet as pq

    path = TRAIN if source == "training" else EVALUATION
    if not path.is_file():
        if source == "evaluation":
            # An empty catalog lets the page explain that no actual labels are connected.
            return pd.DataFrame(columns=SERIES_KEYS)
        raise HTTPException(
            409, "Connect the training Parquet file to browse local series."
        )

    # Reading the target lets the selector exclude identifier rows that have no
    # actual value. Only the three keys are kept in memory after that check.
    pieces = []
    for batch in pq.ParquetFile(path).iter_batches(
        columns=[*SERIES_KEYS, TARGET], batch_size=200_000
    ):
        frame = batch.to_pandas()
        valid_rows = frame[TARGET].notna() & frame[list(SERIES_KEYS)].notna().all(axis=1)
        observed = frame.loc[valid_rows, list(SERIES_KEYS)]
        if not observed.empty:
            pieces.append(observed.drop_duplicates())
    if not pieces:
        return pd.DataFrame(columns=SERIES_KEYS)
    return pd.concat(pieces, ignore_index=True).drop_duplicates()
