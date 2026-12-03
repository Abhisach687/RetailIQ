"""Bounded, read-only summaries over the connected RetailIQ Parquet data."""

from collections import defaultdict
from datetime import date
from functools import lru_cache
import re

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from fastapi import HTTPException

from ..config import PROJECT

_DATE_RANGE = re.compile(
    r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\s*(?:to|through|and|[-\u2013])\s*"
    r"(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b",
    re.IGNORECASE,
)
_FULL_DATE = re.compile(r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b")
_MONTH_NAME = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)
_DIMENSIONS = {
    "weekday_class": re.compile(r"\bweekday\s*(?:vs\.?|versus|and|to|with|/)\s*weekend\b|\bweekends?\b|\bweekdays\b", re.I),
    "day_of_week": re.compile(r"\b(?:weekday|weekend|day of (?:the )?week|by day)\b", re.I),
    "month": re.compile(r"\b(?:by month|monthly|month over month|seasonality by month|trend over time|over time|monthly trend)\b", re.I),
    "date": re.compile(r"\b(?:daily|by date|each date|trend by day|daily trend|spike|day to day)\b", re.I),
    "city_id": re.compile(r"\b(?:by )?cities\b|\bby city\b", re.I),
    "store_id": re.compile(r"\b(?:by )?stores\b|\bby store\b", re.I),
    "product_id": re.compile(r"\b(?:by )?products?\b", re.I),
    "management_group_id": re.compile(r"\bmanagement groups?\b", re.I),
    "first_category_id": re.compile(r"\b(?:first|level one|level 1) categories\b", re.I),
    "second_category_id": re.compile(r"\b(?:second|level two|level 2) categories\b", re.I),
    "third_category_id": re.compile(r"\b(?:third|level three|level 3) categories\b", re.I),
    "activity_flag": re.compile(r"\b(?:by )?activity(?: flag)?\b", re.I),
    "holiday_flag": re.compile(r"\b(?:by )?holidays?(?: flag)?\b", re.I),
    "hour": re.compile(r"\b(?:hourly|by hour|hour of (?:the )?day|time of day)\b", re.I),
}
_ID_FILTERS = {
    name: re.compile(rf"\b{name}(?:_id|\s+id)?\s*(?:is|=|:)?\s*(\d+)\b", re.I)
    for name in ("city", "store", "product")
}
_RANKING = re.compile(r"\b(?:top|highest|largest|most|bottom|lowest|smallest|least|rank|ranking)\b", re.I)
_MEAN = re.compile(r"\b(?:average|mean|per row|typical)\b", re.I)
_DISTRIBUTION = re.compile(r"\b(?:distribution|quartiles?|percentiles?|quantiles?)\b", re.I)
_STOCKOUT = re.compile(r"\bstock.?outs?\b|\bavailability\b", re.I)
_CORRELATION = re.compile(r"\b(?:correlat\w*|relationship|associated|association)\b", re.I)
_FEATURES = {
    "discount": re.compile(r"\bdiscounts?\b", re.I),
    "precpt": re.compile(r"\b(?:precipitation|precpt|precip)\b", re.I),
    "avg_temperature": re.compile(r"\b(?:temperature|avg_temperature)\b", re.I),
    "avg_humidity": re.compile(r"\b(?:humidity|avg_humidity)\b", re.I),
    "avg_wind_level": re.compile(r"\b(?:wind|avg_wind_level)\b", re.I),
    "activity_flag": re.compile(r"\bactivity(?: flag)?\b", re.I),
    "holiday_flag": re.compile(r"\bholidays?|holiday flag\b", re.I),
    "stock_hour6_22_cnt": re.compile(r"\bstock.?outs?|stock count|availability\b", re.I),
}


def _parse_date_range(question):
    match = _DATE_RANGE.search(question)
    def parse(text):
        year, month, day = re.split(r"[-/]", text)
        return date(int(year), int(month), int(day))

    if match:
        try:
            start, end = parse(match.group(1)), parse(match.group(2))
        except ValueError as exc:
            raise HTTPException(422, "Use valid dates in YYYY-MM-DD to YYYY-MM-DD format.") from exc
        if start > end:
            raise HTTPException(422, "The start date must be on or before the end date.")
        return start.isoformat(), end.isoformat()

    dates = _FULL_DATE.findall(question)
    if len(dates) > 1:
        raise HTTPException(422, "Separate two dataset dates with 'to', 'through', or 'and'.")
    if dates:
        try:
            selected = parse(dates[0]).isoformat()
        except ValueError as exc:
            raise HTTPException(422, "Use a valid date in YYYY-MM-DD format.") from exc
        return selected, selected

    years = re.findall(r"\b(20\d{2})\b", question)
    if years and _MONTH_NAME.search(question):
        raise HTTPException(422, "For month-specific analysis, provide exact dates in YYYY-MM-DD to YYYY-MM-DD format.")
    if len(set(years)) > 1:
        raise HTTPException(422, "For a multi-year dataset range, provide exact dates in YYYY-MM-DD to YYYY-MM-DD format.")
    if years:
        return f"{years[0]}-01-01", f"{years[0]}-12-31"
    return None


def _dimension(question):
    # Prefer specific entity and calendar dimensions over the generic word "day".
    for name in (
        "first_category_id", "second_category_id", "third_category_id",
        "management_group_id", "product_id", "store_id", "city_id",
        "activity_flag", "holiday_flag", "hour", "weekday_class", "day_of_week", "month", "date",
    ):
        if _DIMENSIONS[name].search(question):
            return name
    return None


def _dataset_names(question):
    both = bool(
        re.search(r"\b(?:both|training and (?:evaluation|held.?out)|train and eval)\b", question, re.I)
        or re.search(r"\btraining\b.*\b(?:evaluation|held.?out)\b|\b(?:evaluation|held.?out)\b.*\btraining\b", question, re.I)
    )
    if both:
        return ["train", "eval"]
    if re.search(r"\b(?:eval(?:uation)?|held.?out|test set)\b", question, re.I):
        return ["eval"]
    return ["train"]


def _filters(question, columns):
    selected = {}
    for name, pattern in _ID_FILTERS.items():
        match = pattern.search(question)
        column = name + "_id"
        if match and column in columns:
            selected[column] = int(match.group(1))
    return selected


def _format_group(dimension, value):
    if dimension == "day_of_week":
        return str(value)
    if dimension == "month":
        return str(value)
    if dimension == "date":
        return str(value)
    if pd.isna(value):
        return "unknown"
    return int(value) if isinstance(value, (int, float)) and float(value).is_integer() else str(value)


def _summarize_file(name, question, date_range, dimension, filters):
    relative = f"datasets/raw/{name}.parquet"
    path = PROJECT / relative
    if not path.is_file():
        return {"dataset": name, "available": False, "source": relative}

    parquet = pq.ParquetFile(path)
    available_columns = set(parquet.schema_arrow.names)
    required = {"dt", "sale_amount", "city_id", "store_id", "product_id"}
    missing = sorted(required - available_columns)
    if missing:
        raise HTTPException(422, f"{relative} is missing required analysis columns: {', '.join(missing)}")

    dimension = dimension if dimension in available_columns or dimension in {"day_of_week", "weekday_class", "month", "date", "hour"} else None
    if dimension == "hour" and "hours_sale" not in available_columns:
        raise HTTPException(422, f"{relative} does not contain the hourly sales array needed for an hourly summary.")
    selected_filters = {key: value for key, value in filters.items() if key in available_columns}
    hourly = dimension == "hour"
    stock_column = "stock_hour6_22_cnt" if not hourly and _STOCKOUT.search(question) and "stock_hour6_22_cnt" in available_columns else None
    hourly_sales_column = "hours_sale" if hourly and "hours_sale" in available_columns else None
    hourly_stock_column = (
        "hours_stock_status"
        if hourly and _STOCKOUT.search(question) and "hours_stock_status" in available_columns
        else None
    )
    feature = next(
        (name for name, pattern in _FEATURES.items() if pattern.search(question) and name in available_columns),
        None,
    ) if _CORRELATION.search(question) else None
    columns = list(dict.fromkeys([
        "dt", "sale_amount", "city_id", "store_id", "product_id", *selected_filters.keys(),
        *([dimension] if dimension and dimension in available_columns else []),
        *([stock_column] if stock_column else []),
        *([feature] if feature else []),
        *([hourly_sales_column] if hourly_sales_column else []),
        *([hourly_stock_column] if hourly_stock_column else []),
    ]))

    row_count = 0
    target_count = 0
    target_missing = 0
    target_sum = 0.0
    target_sum_sq = 0.0
    target_min = None
    target_max = None
    distribution_values = []
    grouped = defaultdict(lambda: [0, 0.0])
    stock = {"known_rows": 0, "stockout_rows": 0, "unknown_rows": 0, "stockout_sales_sum": 0.0, "stockout_sales_count": 0, "available_sales_sum": 0.0, "available_sales_count": 0}
    pair_stats = [0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hourly_sales_sum = np.zeros(24, dtype="float64")
    hourly_sales_count = np.zeros(24, dtype="int64")
    hourly_stockout_count = np.zeros(24, dtype="int64")
    hourly_stock_count = np.zeros(24, dtype="int64")
    first_date = None
    last_date = None
    entity_ids = {name: set() for name in ("city_id", "store_id", "product_id")}
    series_ids = set()

    for batch in parquet.iter_batches(columns=columns, batch_size=250_000):
        frame = batch.to_pandas()
        dates = pd.to_datetime(frame["dt"], errors="coerce")
        mask = dates.notna()
        if date_range:
            mask &= dates.ge(pd.Timestamp(date_range[0])) & dates.le(pd.Timestamp(date_range[1]))
        for column, value in selected_filters.items():
            mask &= frame[column].eq(value)
        if not mask.any():
            continue

        frame = frame.loc[mask].copy()
        dates = dates.loc[mask]
        row_count += len(frame)
        for column, identifiers in entity_ids.items():
            identifiers.update(int(value) for value in frame[column].dropna().unique())
        series_ids.update(
            (int(city), int(store), int(product))
            for city, store, product in frame[["city_id", "store_id", "product_id"]]
            .dropna()
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        batch_first, batch_last = dates.min(), dates.max()
        first_date = batch_first if first_date is None else min(first_date, batch_first)
        last_date = batch_last if last_date is None else max(last_date, batch_last)

        values = pd.to_numeric(frame["sale_amount"], errors="coerce")
        valid = values.notna()
        target_missing += int((~valid).sum())
        if valid.any():
            clean = values.loc[valid].astype("float64")
            target_count += int(clean.count())
            target_sum += float(clean.sum())
            target_sum_sq += float((clean * clean).sum())
            batch_min, batch_max = float(clean.min()), float(clean.max())
            target_min = batch_min if target_min is None else min(target_min, batch_min)
            target_max = batch_max if target_max is None else max(target_max, batch_max)
            if _DISTRIBUTION.search(question):
                distribution_values.append(clean.to_numpy(copy=True))

        if hourly_sales_column:
            try:
                hourly_sales = np.stack(frame[hourly_sales_column].to_numpy()).astype("float64", copy=False)
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"{relative} has malformed 24-value hourly sales rows.") from exc
            if hourly_sales.shape[1] != 24:
                raise HTTPException(422, f"{relative} has hourly sales rows that are not 24 values long.")
            hourly_valid = np.isfinite(hourly_sales)
            hourly_sales_sum += np.where(hourly_valid, hourly_sales, 0.0).sum(axis=0)
            hourly_sales_count += hourly_valid.sum(axis=0)

        if hourly_stock_column:
            try:
                hourly_status = np.stack(frame[hourly_stock_column].to_numpy())
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"{relative} has malformed hourly stock-status rows.") from exc
            if hourly_status.shape[1] != 24:
                raise HTTPException(422, f"{relative} has hourly stock-status rows that are not 24 values long.")
            known_status = np.isfinite(hourly_status)
            hourly_stock_count += known_status.sum(axis=0)
            hourly_stockout_count += (known_status & (hourly_status == 1)).sum(axis=0)

        if feature:
            predictor = pd.to_numeric(frame[feature], errors="coerce")
            paired = valid & predictor.notna()
            if paired.any():
                x = predictor.loc[paired].astype("float64")
                y = values.loc[paired].astype("float64")
                pair_stats[0] += int(paired.sum())
                pair_stats[1] += float(x.sum())
                pair_stats[2] += float(y.sum())
                pair_stats[3] += float((x * x).sum())
                pair_stats[4] += float((y * y).sum())
                pair_stats[5] += float((x * y).sum())

        if stock_column:
            stock_values = pd.to_numeric(frame[stock_column], errors="coerce")
            known = stock_values.notna()
            stock["known_rows"] += int(known.sum())
            stock["unknown_rows"] += int((~known).sum())
            stockouts = known & stock_values.gt(0)
            available = known & stock_values.eq(0)
            stock["stockout_rows"] += int(stockouts.sum())
            for row_mask, sum_key, count_key in (
                (stockouts & valid, "stockout_sales_sum", "stockout_sales_count"),
                (available & valid, "available_sales_sum", "available_sales_count"),
            ):
                stock[sum_key] += float(values.loc[row_mask].sum())
                stock[count_key] += int(row_mask.sum())

        if dimension:
            if dimension == "hour":
                # A separate hourly profile is calculated from the nested arrays.
                continue
            elif dimension == "weekday_class":
                keys = pd.Series(np.where(dates.dt.dayofweek < 5, "Weekday", "Weekend"), index=dates.index)
            elif dimension == "day_of_week":
                keys = dates.dt.day_name()
            elif dimension == "date":
                keys = dates.dt.strftime("%Y-%m-%d")
            elif dimension == "month":
                keys = dates.dt.strftime("%Y-%m")
            else:
                keys = frame[dimension]
            by_group = pd.DataFrame({"group": keys, "target": values}).loc[valid]
            partial = by_group.groupby("group", dropna=False)["target"].agg(["count", "sum"])
            for key, row in partial.iterrows():
                current = grouped[_format_group(dimension, key)]
                current[0] += int(row["count"])
                current[1] += float(row["sum"])

    if not row_count:
        return {
            "dataset": name, "available": True, "source": relative,
            "rows_matched": 0, "date_range": date_range, "filters": selected_filters,
        }

    mean = target_sum / target_count if target_count else None
    variance = max(0.0, target_sum_sq / target_count - mean * mean) if target_count else None
    result = {
        "dataset": name,
        "available": True,
        "source": relative,
        "rows_matched": row_count,
        "target_rows": target_count,
        "target_missing_rows": target_missing,
        "unique_entities": {
            "cities": len(entity_ids["city_id"]),
            "stores": len(entity_ids["store_id"]),
            "products": len(entity_ids["product_id"]),
            "city_store_product_series": len(series_ids),
        },
        "observed_date_bounds": [str(first_date.date()), str(last_date.date())],
        "filters": selected_filters,
        "requested_date_range": date_range,
        "sale_amount": {
            "meaning": "globally normalized daily sales quantity; not raw units or revenue",
            "sum_normalized_values": target_sum if target_count else None,
            "mean_per_observed_row": mean,
            "std_per_observed_row": variance ** 0.5 if variance is not None else None,
            "min": target_min,
            "max": target_max,
        },
        "aggregation_note": "Group totals and averages use rows with an observed sale_amount; missing values were excluded, not replaced with zero.",
        "grain_and_denominator": "Rows are daily city-store-product observations. Group means weight each observed row equally, so longer or more complete series contribute more rows; this is not an equal-weight series average.",
    }
    if distribution_values:
        values = pd.Series(pd.concat([pd.Series(part) for part in distribution_values], ignore_index=True))
        result["sale_amount_quantiles"] = {
            f"p{int(percentile * 100)}": float(value)
            for percentile, value in values.quantile([0.25, 0.5, 0.75, 0.9, 0.95]).items()
        }
    if dimension and not hourly:
        groups = [
            {"group": key, "rows": count, "normalized_target_sum": total, "normalized_target_mean": total / count}
            for key, (count, total) in grouped.items() if count
        ]
        descending = not bool(re.search(r"\b(?:bottom|lowest|smallest|least)\b", question, re.I))
        if dimension == "day_of_week":
            weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            groups.sort(key=lambda item: weekdays.index(item["group"]) if item["group"] in weekdays else 7)
        elif dimension == "weekday_class":
            groups.sort(key=lambda item: ["Weekday", "Weekend"].index(item["group"]) if item["group"] in {"Weekday", "Weekend"} else 2)
        elif dimension in {"date", "month"} and not _RANKING.search(question):
            groups.sort(key=lambda item: item["group"])
            group_limit = 14 if dimension == "date" else 12
            groups = groups[-group_limit:]
            result["group_results_note"] = f"Showing the latest {group_limit} {dimension} groups in chronological order."
        else:
            metric = "normalized_target_mean" if _MEAN.search(question) else "normalized_target_sum"
            groups.sort(key=lambda item: item[metric], reverse=descending)
            groups = groups[:10]
        result["grouping"] = dimension
        result["group_results"] = groups

    if hourly:
        result["grouping"] = "hour"
        result["hourly_summary"] = [
            {
                "hour": f"{hour:02d}:00",
                "mean_observed_hourly_sales_per_series_day": (
                    float(hourly_sales_sum[hour] / hourly_sales_count[hour])
                    if hourly_sales_count[hour] else None
                ),
                "observed_sales_rows": int(hourly_sales_count[hour]),
                **({
                    "recorded_stockout_rows": int(hourly_stockout_count[hour]),
                    "known_stock_status_rows": int(hourly_stock_count[hour]),
                    "recorded_stockout_rate_pct": (
                        float(100 * hourly_stockout_count[hour] / hourly_stock_count[hour])
                        if hourly_stock_count[hour] else None
                    ),
                } if hourly_stock_column else {}),
            }
            for hour in range(24)
        ]
        result["hourly_summary_note"] = (
            "Hourly sales and stock status are descriptive within-day records. "
            "Their within-hour event order is unknown, so the comparison does not estimate lost demand."
        )

    if stock_column:
        known = stock["known_rows"]
        result["stockout_summary"] = {
            "definition": "recorded stock_hour6_22_cnt > 0 among rows with a known stock count",
            "known_stock_rows": known,
            "stock_count_missing_rows": stock["unknown_rows"],
            "rows_with_recorded_stockout": stock["stockout_rows"],
            "row_share_with_recorded_stockout_pct": 100 * stock["stockout_rows"] / known if known else None,
            "mean_normalized_target_on_stockout_rows": stock["stockout_sales_sum"] / stock["stockout_sales_count"] if stock["stockout_sales_count"] else None,
            "mean_normalized_target_on_zero_stockout_rows": stock["available_sales_sum"] / stock["available_sales_count"] if stock["available_sales_count"] else None,
            "interpretation_limit": "These are descriptive associations in recorded rows, not an estimate of lost demand or a causal stockout effect.",
        }
    if _CORRELATION.search(question):
        if not feature:
            result["correlation"] = {
                "available_features": [name for name in _FEATURES if name in available_columns],
                "note": "Name one listed feature to request its Pearson correlation with sale_amount.",
            }
        else:
            count, sum_x, sum_y, sum_x2, sum_y2, sum_xy = pair_stats
            covariance = sum_xy - sum_x * sum_y / count if count else None
            variance_x = sum_x2 - sum_x * sum_x / count if count else None
            variance_y = sum_y2 - sum_y * sum_y / count if count else None
            denominator = (max(0.0, variance_x) * max(0.0, variance_y)) ** 0.5 if count else 0
            result["correlation"] = {
                "feature": feature,
                "target": "sale_amount (globally normalized daily sales quantity)",
                "pearson_r": covariance / denominator if denominator else None,
                "paired_rows": count,
                "interpretation_limit": "Pearson r describes linear association in the selected observed rows. It does not estimate a causal effect; seasonality, product mix, availability, and other confounders may explain the pattern.",
            }
    return result


def _analyze(question):
    """Summarize target values by common dimensions, dates, and safe filters."""
    date_range = _parse_date_range(question)
    dimension = _dimension(question)
    summaries = []
    for name in _dataset_names(question):
        path = PROJECT / f"datasets/raw/{name}.parquet"
        columns = set(pq.ParquetFile(path).schema_arrow.names) if path.is_file() else set()
        summaries.append(
            _summarize_file(name, question, date_range, dimension, _filters(question, columns))
        )
    return {
        "source": "connected datasets/raw/train.parquet and/or eval.parquet",
        "method": "Read-only Parquet scan over selected columns; no model is fitted and no missing sales were filled.",
        "summaries": summaries,
    }


@lru_cache(maxsize=48)
def _cached_analysis(question, file_signature):
    return _analyze(question)


def analyze(question):
    """Reuse an exact read-only analysis until its source Parquet files change."""
    signature = tuple(
        (name, path.stat().st_mtime_ns, path.stat().st_size)
        for name in ("train", "eval")
        if (path := PROJECT / f"datasets/raw/{name}.parquet").is_file()
    )
    return _cached_analysis(question, signature)
