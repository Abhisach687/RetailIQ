"""Read exact scores from the shared scorecard or a selected saved series."""

import re

import numpy as np

from .. import results

METRICS = {
    "mae": ("MAE", "mae"),
    "wape_pct": ("WAPE", "wape_pct"),
    "rmse": ("RMSE", "rmse"),
    "mase": ("MASE", "mase"),
    "macro_series_mae": ("series-average MAE", "macro_series_mae"),
    "source_finite_coverage_pct": ("prediction coverage", "source_finite_coverage_pct"),
}


def metric_for(question):
    text = question.casefold()
    if re.search(r"\b(?:coverage|available predictions?)\b", text):
        return "source_finite_coverage_pct"
    if re.search(r"\b(?:series[- ]average|macro)\b", text):
        return "macro_series_mae"
    if re.search(r"\bwape\b", text):
        return "wape_pct"
    if re.search(r"\brmse\b", text):
        return "rmse"
    if re.search(r"\bmase\b", text):
        return "mase"
    return "mae"


def _series_score(model, split, series, metric):
    frame = results.predictions(model, split)
    for key, value in series.items():
        frame = frame[frame[{"city": "city_id", "store": "store_id", "product": "product_id"}[key]] == value]
    expected = len(frame)
    finite = frame.prediction.notna() if "prediction" in frame else np.zeros(expected, dtype=bool)
    paired = frame.dropna(subset=["actual", "prediction"])
    if paired.empty:
        return None, expected, int(np.asarray(finite).sum())
    error = paired.prediction.to_numpy(float) - paired.actual.to_numpy(float)
    absolute = np.abs(error)
    if metric == "mae" or metric == "macro_series_mae":
        value = float(absolute.mean())
    elif metric == "wape_pct":
        denominator = float(np.abs(paired.actual.to_numpy(float)).sum())
        value = float(100 * absolute.sum() / denominator) if denominator else None
    elif metric == "rmse":
        value = float(np.sqrt(np.square(error).mean()))
    elif metric == "mase":
        scales = paired.get("mase_scale")
        if scales is None:
            value = None
        else:
            scales = scales.to_numpy(float)
            usable = np.isfinite(scales) & (scales > 0)
            value = float(np.mean(absolute[usable] / scales[usable])) if usable.any() else None
    else:
        value = float(100 * np.asarray(finite, dtype=bool).sum() / max(1, expected))
    return value, expected, int(np.asarray(finite).sum())


def rank_models(question, model, split, series=None):
    """Return metric rows for the named scope, with winner comparisons by default."""
    metric = metric_for(question)
    label, column = METRICS[metric]
    score_rows = results.scores()
    split_label = results.SPLITS[split]
    score_rows = score_rows[score_rows.split == split_label]
    comparison = bool(re.search(
        r"\b(?:which model|compare models?|rank models?|all models|every model|"
        r"lowest|highest|best|worst|leaderboard|winner)\b", question, re.I
    ))
    model_ids = score_rows.model.astype(str).drop_duplicates().tolist() if comparison else [model]
    series = {key: value for key, value in (series or {}).items() if value is not None} or None
    output = []
    for model_id in model_ids:
        matching = score_rows[score_rows.model == model_id]
        if matching.empty:
            continue
        row = matching.iloc[0]
        source = "metrics/model_comparison/model_comparison.csv"
        scope = "shared scored rows"
        if series:
            try:
                value, expected, finite = _series_score(model_id, split, series, metric)
            except (OSError, ValueError, KeyError):
                continue
            source = f"metrics/{model_id}/{split}_predictions.csv"
            filters = ", ".join(f"{key} {value}" for key, value in series.items())
            scope = f"{filters} ({finite}/{expected} rows with predictions)"
        else:
            value = row.get(column)
        if value is None or not np.isfinite(float(value)):
            continue
        output.append({
            "model": model_id,
            "label": str(row.get("label", model_id)),
            "value": float(value),
            "metric": label,
            "split": split_label,
            "source": source,
            "scope": scope,
            "rows": int(row.get("rows_scored", 0)),
        })
    ascending = metric != "source_finite_coverage_pct"
    if re.search(r"\b(?:highest|worst|largest|maximum|max)\b", question, re.I):
        ascending = False
    output.sort(key=lambda item: item["value"], reverse=not ascending)
    if not output:
        return []
    best = output[0]
    cards = []
    for position, item in enumerate(output, start=1):
        direction = "lowest" if ascending else "highest"
        text = (
            f"{item['label']} has {direction} {label} {item['value']:.4f} "
            f"for {split_label.lower()}, using {item['scope']}."
            if position == 1 or not comparison
            else f"{item['label']}: {label} {item['value']:.4f} for {split_label.lower()}, using {item['scope']}."
        )
        cards.append({
            "source": item["source"],
            "text": text,
            "relevance": 1 / position,
            "model": item["model"],
            "label": item["label"],
            "value": item["value"],
            "metric": label,
            "split": split_label,
            "scope": item["scope"],
            "winner": item["model"] == best["model"],
        })
    return cards
