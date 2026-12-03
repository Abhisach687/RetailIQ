"""Read saved forecast rows or run the selected local model."""

from .. import inference, results
from ..range_forecast import HistoryQuery, RangeQuery, lookup


def archive(query: RangeQuery):
    """Return recorded actuals and forecasts for an inclusive date range."""
    return lookup(query)


def predict(query: RangeQuery):
    """Run a local model for a supported forward date range."""
    return inference.run(query)


def series_week(model, split, origin, city, store, product):
    """Read one saved forecast window without recalculating the model."""
    return results.forecast(model, split, origin, city, store, product)


def series_history(query: HistoryQuery):
    """Join one product's observed training sales and saved evaluation predictions.

    For trained regressors, include a final-model fit on the training rows. The
    result labels that fit as in-sample so it is not confused with validation.
    Models without a saved fitted line still return their observed and archived
    history, with a clear explanation of what is missing.
    """
    from fastapi import HTTPException

    fitted = True
    fit_note = None
    try:
        timeline = inference.timeline(
            query.model, query.city, query.store, query.product, fitted=True
        )
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        # Baselines, TimesFM, or an unavailable checkpoint may have no fitted
        # training line. The actual training data and saved evaluation rows are
        # still useful, so return those instead of failing the whole question.
        fitted = False
        fit_note = exc.detail
        timeline = inference.timeline(
            query.model, query.city, query.store, query.product, fitted=False
        )

    rows = timeline["rows"]
    has_fit = any(row.get("fitted") is not None for row in rows)
    sources = []
    if timeline.get("training_data"):
        sources.append("datasets/raw/train.parquet")
    for split in results.SPLITS:
        sources.append(f"metrics/{query.model}/{split}_predictions.csv")

    explanation = fit_note
    if fitted and not has_fit:
        explanation = "No training rows were available for the selected series."
    elif not fitted:
        explanation = fit_note or "This model does not provide an in-sample training fit."

    return {
        "query": query.model_dump(),
        "mode": "saved series history",
        "training_fit_available": has_fit,
        "training_fit_note": explanation,
        "sources": sources,
        "daily": rows,
    }
