"""Answer date-range questions using predictions made by the selected model."""

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from . import results


class HistoryQuery(BaseModel):
    """A complete city–store–product selection for a historical timeline."""

    model: str = Field(min_length=1)
    city: int = Field(ge=0)
    store: int = Field(ge=0)
    product: int = Field(ge=0)


class RangeQuery(BaseModel):
    """Inclusive dates. Omitted location filters aggregate across their members."""

    model: str = Field(description="Exact model ID from the supplied catalog")
    start: date
    end: date
    city: int | None = None
    store: int | None = None
    product: int | None = None
    split: Literal["validation", "holdout", "both"] = "both"

    @model_validator(mode="after")
    def chronological(self):
        """Reject an inverted interval rather than silently swapping dates."""
        if self.end < self.start:
            raise ValueError("The end date precedes the start date.")
        return self


def lookup(query: RangeQuery):
    """Sum normalized sales over matched product-days and report date coverage.

    The source evaluation has disjoint weekly origins. If a future run has
    overlapping dates, keep the latest saved origin per series and target day.
    """
    splits = results.SPLITS if query.split == "both" else [query.split]
    frames = []
    sources = []
    available = set()
    for split in splits:
        frame = results.predictions(query.model, split)
        scoped_all = frame
        for field in ["city", "store", "product"]:
            value = getattr(query, field)
            if value is not None:
                scoped_all = scoped_all[scoped_all[field + "_id"] == value]
        available.update(scoped_all.dt.unique())
        scoped = scoped_all[
            scoped_all.dt.between(query.start.isoformat(), query.end.isoformat())
        ].copy()
        if not scoped.empty:
            scoped["split"] = split
            frames.append(scoped)
            sources.append(f"metrics/{query.model}/{split}_predictions.csv")
    result = {
        "query": query.model_dump(mode="json"),
        "available_from": min(available) if available else None,
        "available_to": max(available) if available else None,
        "requested_days": (query.end - query.start).days + 1,
        "sources": sources
        or [f"metrics/{query.model}/{s}_predictions.csv" for s in splits],
        "daily": [],
    }
    if not frames:
        return result
    rows = (
        pd.concat(frames)
        .sort_values("fold_origin")
        .drop_duplicates([*results.KEYS, "dt"], keep="last")
    )
    predicted = rows.dropna(subset=["prediction"])
    grouped = predicted.groupby(["dt", "split"], as_index=False).agg(
        prediction=("prediction", "sum"),
        series_count=("prediction", "count"),
        actual=("actual", "sum"),
        actual_series_count=("actual", "count"),
        origin_from=("fold_origin", "min"),
        origin_to=("fold_origin", "max"),
    )
    # An aggregate actual is valid only when every predicted series has an
    # observed label. Keep forecasts visible when labels are missing.
    grouped["actual"] = grouped.actual.where(
        grouped.actual_series_count == grouped.series_count
    )
    result["daily"] = results.records(grouped)
    paired = rows.dropna(subset=["actual", "prediction"])
    result["prediction_total"] = float(predicted.prediction.sum())
    result["actual_total"] = (
        float(paired.actual.sum()) if len(paired) == len(predicted) else None
    )
    result["scored_rows"] = len(paired)
    result["prediction_rows"] = len(predicted)
    result["row_mae"] = (
        float((paired.prediction - paired.actual).abs().mean()) if len(paired) else None
    )
    return result
