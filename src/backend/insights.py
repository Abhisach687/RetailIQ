"""Data-derived facts for the overview and beginner-friendly guide pages."""

from functools import lru_cache

import pandas as pd
import pyarrow.parquet as pq

from src.data import SERIES_KEYS

from . import results
from .config import PROJECT


def _series_coverage(path):
    """Count each series' observed dates and detect gaps inside its date span."""
    file = pq.ParquetFile(path)
    columns = [*SERIES_KEYS, "dt", "sale_amount", "stock_hour6_22_cnt"]
    series = {}
    sales_sum = {"weekday": 0.0, "weekend": 0.0}
    sales_count = {"weekday": 0, "weekend": 0}
    rows_with_stock_data = 0
    stockout_rows = 0

    for batch in file.iter_batches(columns=columns, batch_size=250_000):
        frame = batch.to_pandas()
        dates = pd.to_datetime(frame["dt"], errors="coerce")
        frame["_date"] = dates
        weekend = dates.dt.dayofweek >= 5
        for name, mask in (("weekday", ~weekend), ("weekend", weekend)):
            observed = frame.loc[mask, "sale_amount"].dropna()
            sales_sum[name] += float(observed.sum())
            sales_count[name] += int(observed.count())

        stock = frame["stock_hour6_22_cnt"]
        known_stock = stock.notna()
        rows_with_stock_data += int(known_stock.sum())
        stockout_rows += int((stock[known_stock] > 0).sum())

        grouped = (
            frame.groupby(SERIES_KEYS, sort=False)
            .agg(observations=("_date", "nunique"), first_date=("_date", "min"), last_date=("_date", "max"))
            .reset_index()
        )
        for city, store, product, count, first, last in grouped.itertuples(index=False, name=None):
            key = (int(city), int(store), int(product))
            current = series.get(key)
            if current is None:
                series[key] = [int(count), first, last]
            else:
                current[0] += int(count)
                current[1] = min(current[1], first)
                current[2] = max(current[2], last)

    gaps = sum(
        (last - first).days + 1 > count
        for count, first, last in series.values()
    )
    means = {
        name: sales_sum[name] / sales_count[name] if sales_count[name] else None
        for name in ("weekday", "weekend")
    }
    weekend_change_pct = None
    if means["weekday"] not in (None, 0) and means["weekend"] is not None:
        weekend_change_pct = (means["weekend"] / means["weekday"] - 1) * 100

    return {
        "observations": int(file.metadata.num_rows),
        "series": len(series),
        "first_date": str(min(v[1] for v in series.values()).date()) if series else None,
        "last_date": str(max(v[2] for v in series.values()).date()) if series else None,
        "weekday_mean": means["weekday"],
        "weekend_mean": means["weekend"],
        "weekend_change_pct": weekend_change_pct,
        "stockout_share_pct": 100 * stockout_rows / rows_with_stock_data if rows_with_stock_data else None,
        "series_with_internal_gaps": gaps,
        "series_with_internal_gaps_pct": 100 * gaps / len(series) if series else None,
    }


def _evaluation_coverage(path):
    """Describe actual evaluation labels without reading nested hourly arrays."""
    if not path.is_file():
        return {"available": False}
    frame = pd.read_parquet(path, columns=[*SERIES_KEYS, "dt"])
    frame["dt"] = pd.to_datetime(frame.dt, errors="coerce")
    return {
        "available": True,
        "observations": int(len(frame)),
        "series": int(frame[SERIES_KEYS].drop_duplicates().shape[0]),
        "first_date": str(frame.dt.min().date()),
        "last_date": str(frame.dt.max().date()),
    }


@lru_cache(maxsize=1)
def training_summary():
    """Read a compact, cached summary from the connected training Parquet file."""
    path = PROJECT / "datasets/raw/train.parquet"
    if not path.is_file():
        return {"available": False, "reason": "datasets/raw/train.parquet is not connected."}
    return {"available": True, **_series_coverage(path)}


@lru_cache(maxsize=1)
def evaluation_summary():
    """Read a compact, cached summary from the connected evaluation labels."""
    path = PROJECT / "datasets/raw/eval.parquet"
    return _evaluation_coverage(path)


def project_summary(model):
    """Combine source data coverage with ranges found in saved model predictions."""
    score_rows = results.scores()
    available_models = score_rows.drop_duplicates("model")[["model", "label"]].to_dict("records")
    split_summaries = {}
    horizon_days = results.horizon_days(model)
    for split, label in results.SPLITS.items():
        prediction_rows = results.predictions(model, split)
        split_scores = score_rows[(score_rows.model == model) & (score_rows.split == label)]
        score = results.records(split_scores)[0] if not split_scores.empty else {}
        split_summaries[split] = {
            "label": label,
            "first_date": str(prediction_rows.dt.min()),
            "last_date": str(prediction_rows.dt.max()),
            "forecast_origins": int(prediction_rows.fold_origin.nunique()),
            "saved_prediction_rows": int(len(prediction_rows)),
            "series": int(prediction_rows[SERIES_KEYS].drop_duplicates().shape[0]),
            "score": score,
        }

    return {
        "selected_model": model,
        "models": available_models,
        "model_count": len(available_models),
        "forecast_horizon_days": horizon_days,
        "training": training_summary(),
        "evaluation": evaluation_summary(),
        "splits": split_summaries,
    }
