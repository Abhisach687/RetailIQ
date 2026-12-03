"""Evidence-first RetailIQ assistant with typed forecast and document tools."""

import calendar
import json
import logging
import os
import re
from datetime import date

from fastapi import HTTPException

from .. import analyst, inference, results
from ..range_forecast import RangeQuery, lookup
from ..tools import dataset, metrics, project
from .scope import (
    greeting_reply,
    help_reply,
    is_greeting,
    is_help_command,
    out_of_scope_reply,
)

LOGGER = logging.getLogger(__name__)
_MONTHS = {name.casefold(): index for index, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.casefold(): index for index, name in enumerate(calendar.month_abbr) if name})
_MONTH_PATTERN = "january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec"
_DATE_TOKEN = re.compile(
    rf"(?<![A-Za-z0-9])(?P<iso>20\d{{2}}[-/]\d{{1,2}}[-/]\d{{1,2}})(?!\d)"
    # Month/year must precede month/day: otherwise "July 2026" is read as
    # July 20 followed by the unrelated year 2026.
    rf"|(?<![A-Za-z0-9])(?P<month_year>(?:{_MONTH_PATTERN})\s+20\d{{2}})(?!\d)"
    rf"|(?<![A-Za-z0-9])(?P<month_day>(?:{_MONTH_PATTERN})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*20\d{{2}})?)(?!\d)"
    rf"|(?<![A-Za-z0-9])(?P<day_month>\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_PATTERN})(?:,?\s*20\d{{2}})?)(?!\d)"
    rf"|(?<![A-Za-z0-9])(?P<year>20\d{{2}})(?!\d)",
    re.IGNORECASE,
)
_DATE_SEPARATOR = re.compile(r"\s*(?:to|through|until|and|[\-\u2013\u2014])\s*", re.I)
_ISO = re.compile(r"^(20\d{2})[-/](\d{1,2})[-/](\d{1,2})$")
_MONTH_DAY = re.compile(rf"^({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s*(20\d{{2}})?$", re.I)
_DAY_MONTH = re.compile(rf"^(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})[,]?\s*(20\d{{2}})?$", re.I)
_MONTH_YEAR = re.compile(rf"^({_MONTH_PATTERN})\s+(20\d{{2}})$", re.I)
_YEAR = re.compile(r"^20\d{2}$")
_FORECAST_CUE = re.compile(
    r"\b(?:forecast(?:ing)?|predict(?:ion|ed|ions)?|actual[- ]?(?:vs\.?|versus)|"
    r"actuals? and predicted|predicted and actuals?|saved forecast|forecast dates?)\b",
    re.I,
)
_SCORE_CUE = re.compile(
    r"\b(?:mae|wape|rmse|mase|prediction coverage|lowest|highest|best model|"
    r"worst model|rank models?|compare models?|model leaderboard|which model|"
    r"model performance|performance|scorecards?|evaluation metrics?|accurate|accuracy|"
    r"how did (?:the )?(?:selected )?model (?:perform|do))\b",
    re.I,
)
_ANALYSIS_CUE = re.compile(
    r"\b(?:how many|count|average|mean|sum|total|distribution|top|highest|largest|"
    r"most|bottom|lowest|smallest|rank|compare|trend|correlation|relationship|"
    r"weekday|weekend|hourly|time of day|pattern)\b",
    re.I,
)
_DATA_CUE = re.compile(
    r"\b(?:dataset|raw data|training data|evaluation data|sales?|rows?|records?|sale_amount|stock.?outs?|"
    r"availability|weekday|weekend|hourly|categories|products?|stores?|cities|"
    r"discounts?|precipitation|temperature|humidity|wind|activity|holidays?)\b",
    re.I,
)
_SCHEMA_CUE = re.compile(r"\b(?:schema|columns?|fields?|data types?|connected data|what data is connected)\b", re.I)
_NOTEBOOK_CUE = re.compile(r"\b(?:notebooks?|eda|initial data assessment|feature engineering)\b", re.I)
_SERIES_REQUEST_CUE = re.compile(
    r"\b(?:this|selected|current|specific)\s+(?:series|product|store|city|location)\b|"
    r"\bfor\s+(?:the\s+)?(?:selected\s+)?series\b",
    re.I,
)
_OVERALL_CUE = re.compile(r"\b(?:overall|all series|across (?:the )?dataset|shared rows?)\b", re.I)


def _context(context):
    """Use supplied dashboard selection; when absent, choose from live score data."""
    context = context or {}
    split = context.get("split") or "validation"
    if split not in results.SPLITS:
        split = "validation"
    model = context.get("model")
    scores = results.scores()
    if not model or model not in set(scores.model.astype(str)):
        eligible = scores[scores.split == results.SPLITS[split]].dropna(subset=["mae"])
        if eligible.empty:
            raise HTTPException(503, "No saved model scorecard is available for this evaluation period.")
        model = str(eligible.sort_values("mae").iloc[0].model)
    results.model_dir(model)
    return {
        "model": str(model),
        "split": split,
        "city": context.get("city"),
        "store": context.get("store"),
        "product": context.get("product"),
    }


def _label(model):
    rows = results.scores()
    found = rows[rows.model.astype(str) == str(model)]
    return str(found.iloc[0].label) if not found.empty else str(model)


def _split_for(question, selected):
    validation = bool(re.search(r"\b(?:rolling\s+)?validation\b", question, re.I))
    holdout = bool(re.search(r"\b(?:held[ -]?out|holdout|test\s+set)\b", question, re.I))
    both = bool(re.search(r"\bboth\b.{0,30}\b(?:periods?|splits?|evaluations?)\b", question, re.I))
    if both or (validation and holdout):
        return "both"
    if holdout:
        return "holdout"
    if validation:
        return "validation"
    return selected


def _split_named_in_question(question):
    return bool(re.search(
        r"\b(?:rolling\s+)?validation\b|\bheld[ -]?out\b|\bholdout\b|\btest\s+set\b|"
        r"\bboth\b.{0,30}\b(?:periods?|splits?|evaluations?)\b",
        question,
        re.I,
    ))


def _parse_token(token):
    token = token.strip()
    match = _ISO.fullmatch(token)
    if match:
        return date(int(match[1]), int(match[2]), int(match[3])), date(int(match[1]), int(match[2]), int(match[3]))
    match = _MONTH_DAY.fullmatch(token)
    if match:
        month, day, year = match.groups()
        if not year:
            return None, None
        first = date(int(year), _MONTHS[month.casefold()], int(day))
        return first, first
    match = _DAY_MONTH.fullmatch(token)
    if match:
        day, month, year = match.groups()
        if not year:
            return None, None
        first = date(int(year), _MONTHS[month.casefold()], int(day))
        return first, first
    match = _MONTH_YEAR.fullmatch(token)
    if match:
        month, year = match.groups()
        month_id = _MONTHS[month.casefold()]
        first = date(int(year), month_id, 1)
        last = date(int(year), month_id, calendar.monthrange(int(year), month_id)[1])
        return first, last
    if _YEAR.fullmatch(token):
        year = int(token)
        return date(year, 1, 1), date(year, 12, 31)
    return None, None


def _parse_requested_dates(question):
    """Parse ISO/named dates and whole months; malformed or yearless dates are explicit."""
    matches = list(_DATE_TOKEN.finditer(question))
    if not matches:
        return None
    candidates = []
    for match in matches:
        token = match.group(0)
        try:
            first, last = _parse_token(token)
        except (ValueError, KeyError):
            return {"error": "Please use a valid date, such as `July 5, 2025`."}
        candidates.append((match.start(), match.end(), first, last, token))
    if any(candidate[2] is None for candidate in candidates):
        explicit_years = {
            int(year)
            for candidate in candidates
            for year in re.findall(r"20\d{2}", candidate[4])
        }
        has_range = (
            len(candidates) >= 2
            and _DATE_SEPARATOR.fullmatch(question[candidates[0][1]:candidates[1][0]])
        )
        if len(explicit_years) != 1 or not has_range:
            return {"error": "Please include a year with the date, for example `July 5, 2025`."}
        year = explicit_years.pop()
        for index, candidate in enumerate(candidates):
            if candidate[2] is None:
                token = f"{candidate[4]} {year}"
                try:
                    first, last = _parse_token(token)
                except (ValueError, KeyError):
                    return {"error": "Please use a valid date, such as `July 5, 2025`."}
                candidates[index] = (candidate[0], candidate[1], first, last, candidate[4])
    if len(candidates) == 1:
        return candidates[0][2].isoformat(), candidates[0][3].isoformat()
    first_match, second_match = candidates[0], candidates[1]
    between = question[first_match[1]:second_match[0]]
    if not _DATE_SEPARATOR.fullmatch(between):
        # A question may mention a date as context and one target date. The final
        # explicit date is the requested point unless it forms a stated range.
        target = candidates[-1]
        return target[2].isoformat(), target[3].isoformat()
    first, last = first_match[2], second_match[3]
    if first_match[3] != first_match[2] and second_match[3] != second_match[2]:
        # Two month/year endpoints represent an inclusive month-to-month interval.
        first, last = first_match[2], second_match[3]
    if first > last:
        return {"error": "The start date must be on or before the end date."}
    return first.isoformat(), last.isoformat()


def _previous_forecast(previous):
    for message in reversed(previous or []):
        if message.get("role") != "assistant":
            continue
        reports = message.get("forecasts", [])
        if reports:
            return reports[-1]
    return None


def _requests_previous_range(question):
    """Recognize short replies that refer to the range just suggested by chat."""
    text = question.casefold()
    return bool(
        re.search(r"\b(?:that|same|available|suggested|recommended|those)\s+(?:saved\s+)?(?:date\s+)?ranges?\b", text)
        or re.search(
            r"\b(?:use|show|give|get|run|predict|forecast|provide|calculate)\b.{0,60}"
            r"\b(?:that|same|available|suggested|recommended)\s+(?:saved\s+)?(?:date\s+)?range\b",
            text,
        )
        or re.search(r"\b(?:available dates|those dates)\b", text)
    )


def _explicit_model(question):
    """Return a registered model only when its ID or display label is named."""
    scores = results.scores().drop_duplicates("model")
    normalized = re.sub(r"[^a-z0-9]+", " ", question.casefold()).strip()
    aliases = []
    for row in scores.itertuples():
        aliases.append((str(row.model).replace("_", " ").casefold(), str(row.model)))
        aliases.append((re.sub(r"[^a-z0-9]+", " ", str(row.label).casefold()).strip(), str(row.model)))
    for alias, model in sorted(aliases, key=lambda item: len(item[0]), reverse=True):
        if alias and re.search(r"\b" + re.escape(alias) + r"\b", normalized):
            return model
    return None


def _model_from_question(question, selected):
    """Honor a model label when explicitly named; otherwise keep the sidebar choice."""
    return _explicit_model(question) or selected


def _complete_series(context):
    return all(context.get(key) is not None for key in ("city", "store", "product"))


def _series_context(question, context):
    """Merge explicit entity IDs into the selected dashboard scope."""
    selected = dict(context or {})
    named = {}
    for key in ("city", "store", "product"):
        match = re.search(rf"\b{key}(?:_id|\s+id)?\s*(?:is|=|:)?\s*(\d+)\b", question, re.I)
        if match:
            named[key] = int(match.group(1))
    selected.update(named)
    return selected, named


def _query(model, split, start, end, context):
    return RangeQuery(
        model=model,
        start=start,
        end=end,
        split=split,
        city=context.get("city"),
        store=context.get("store"),
        product=context.get("product"),
    )


def _saved_bounds(model, split):
    splits = results.SPLITS if split == "both" else [split]
    frames = [results.predictions(model, name) for name in splits]
    starts = [str(frame.dt.min()) for frame in frames if not frame.empty]
    ends = [str(frame.dt.max()) for frame in frames if not frame.empty]
    return (min(starts), max(ends)) if starts and ends else (None, None)


def _fresh_forecast_if_supported(query):
    """Compute only a complete selected series inside the final model horizon."""
    if not all(getattr(query, key) is not None for key in ("city", "store", "product")):
        return None
    cutoff = inference.cutoff()
    if not cutoff:
        return None
    start = date.fromisoformat(str(query.start))
    end = date.fromisoformat(str(query.end))
    first = date.fromisoformat(cutoff)
    horizon = results.horizon_days(query.model)
    if start <= first or (end - first).days > horizon:
        return None
    status = inference.availability(query.model)
    if not status.get("ready"):
        return None
    try:
        return inference.run(query)
    except HTTPException as exc:
        LOGGER.info("Fresh forecast could not run: %s", exc.detail)
        return None


def _forecast_assumptions(context, query, requested, fallback=False):
    assumptions = [f"Model: used {_label(context['model'])} ({context['model']})."]
    split_label = "both saved periods" if query.split == "both" else results.SPLITS[query.split]
    assumptions.append(f"Evaluation period: used {split_label}.")
    if _complete_series(context):
        assumptions.append(
            f"Series: used city {context['city']}, store {context['store']}, product {context['product']}."
        )
    elif any(context.get(key) is not None for key in ("city", "store", "product")):
        filters = ", ".join(
            f"{key} {context[key]}" for key in ("city", "store", "product")
            if context.get(key) is not None
        )
        assumptions.append(
            f"Location: filtered to {filters}; aggregated over unspecified series IDs. Totals are normalized sales."
        )
    else:
        assumptions.append("Location: aggregated matching series; totals are normalized sales, not revenue or units.")
    if requested:
        assumptions.append(f"Dates: requested {requested[0]} to {requested[1]} (inclusive).")
    else:
        assumptions.append(f"Dates: used the saved range {query.start} to {query.end}.")
    if fallback:
        assumptions.append("The requested dates were not fully available; displayed saved rows from the selected period.")
    return assumptions


def _source_cards(sources):
    return [
        {"number": index, "source": source, "text": "Saved project artifact used for this result."}
        for index, source in enumerate(dict.fromkeys(sources), start=1)
    ]


def _forecast_reply(question, context, previous):
    parsed = _parse_requested_dates(question)
    if parsed and "error" in parsed:
        return _reply(parsed["error"], mode="Date needs clarification")
    prior = _previous_forecast(previous)
    reuse_range = bool(prior and _requests_previous_range(question))
    if parsed is None and reuse_range:
        query_data = prior.get("query", {})
        suggested = prior.get("fallback_range") or {}
        start = suggested.get("start") or prior.get("available_from") or query_data.get("start")
        end = suggested.get("end") or prior.get("available_to") or query_data.get("end")
        parsed = (start, end) if start and end else None
    if parsed is None and prior and _DATE_TOKEN.search(question):
        parsed = _parse_requested_dates(question)
    followup = bool(
        prior and parsed
        and (reuse_range or (_DATE_TOKEN.search(question) and not _FORECAST_CUE.search(question)))
    )
    effective_context, named_series = _series_context(question, context)
    model = _model_from_question(question, context["model"])
    split = _split_for(question, context["split"])
    if followup:
        prior_query = prior.get("query", {})
        if not _explicit_model(question) and prior_query.get("model"):
            model = str(prior_query["model"])
        if not _split_named_in_question(question) and prior_query.get("split") in {"validation", "holdout", "both"}:
            split = prior_query["split"]
        for key in ("city", "store", "product"):
            if key in prior_query and key not in named_series:
                effective_context[key] = prior_query[key]
    if _SERIES_REQUEST_CUE.search(question) and not _complete_series(effective_context):
        return _reply(
            "Please select a complete city-store-product series in Forecast explorer, or include all three IDs, "
            "so I can answer for that specific series.",
            mode="Series selection needed",
        )
    if parsed:
        start, end = parsed
    else:
        start, end = _saved_bounds(model, split)
        if not start or not end:
            return _reply(
                f"No saved predictions are connected for {_label(model)} in {results.SPLITS.get(context['split'], context['split'])}.",
                assumptions=[f"Model: used the selected model, {_label(model)}."],
                mode="No saved predictions",
            )
    query = _query(model, split, start, end, effective_context)

    if parsed:
        fresh = _fresh_forecast_if_supported(query)
        if fresh:
            fresh["query"] = query.model_dump(mode="json")
            fresh["available_from"] = str(fresh.get("daily", [{}])[0].get("dt", start))
            fresh["available_to"] = str(fresh.get("daily", [{}])[-1].get("dt", end))
            fresh["requested_range"] = {"start": start, "end": end}
            fresh["mode"] = "computed"
            report = fresh
            fallback = False
        else:
            report = lookup(query)
            fallback = False
    else:
        report = lookup(query)
        fallback = False

    report["requested_range"] = {"start": start, "end": end}
    returned_days = {
        str(row.get("dt")) for row in report.get("daily", []) if row.get("dt")
    }
    expected_days = {
        date.fromordinal(day).isoformat()
        for day in range(
            date.fromisoformat(start).toordinal(),
            date.fromisoformat(end).toordinal() + 1,
        )
    }
    has_gaps = bool(parsed) and not expected_days.issubset(returned_days)
    if not report.get("daily"):
        available_from, available_to = report.get("available_from"), report.get("available_to")
        if available_from and available_to and (available_from, available_to) != (start, end):
            fallback_query = _query(model, split, available_from, available_to, context)
            alternate = lookup(fallback_query)
            if alternate.get("daily"):
                report = alternate
                report["requested_range"] = {"start": start, "end": end}
                report["fallback_range"] = {"start": available_from, "end": available_to}
                report["availability_note"] = "Requested range unavailable; showing the saved range instead."
                fallback = True
        if not report.get("daily"):
            suggestion = (
                f"No saved predictions match {start} to {end} for the selected model, period, and series. "
                "Choose another series or evaluation period, or ask which forecast dates are available."
            )
            return _reply(
                suggestion,
                forecasts=[report],
                assumptions=_forecast_assumptions(effective_context, query, parsed),
                sources=_source_cards(report.get("sources", [])),
                mode="No matching forecast rows",
            )
    else:
        dates = [str(row.get("dt")) for row in report["daily"] if row.get("dt")]
        available_from, available_to = report.get("available_from"), report.get("available_to")
        outside_bounds = available_from and available_to and (start < available_from or end > available_to)
        if parsed and (outside_bounds or has_gaps):
            fallback = True
            useful_fallback = (
                available_from and available_to
                and (available_from, available_to) != (start, end)
                and (available_from < start or available_to > end)
            )
            if useful_fallback:
                alternate = lookup(_query(model, split, available_from, available_to, context))
                if alternate.get("daily"):
                    report = alternate
                    dates = [
                        str(row.get("dt")) for row in report["daily"] if row.get("dt")
                    ]
                    report["requested_range"] = {"start": start, "end": end}
                    report["shown_from"] = min(dates) if dates else available_from
                    report["shown_to"] = max(dates) if dates else available_to
                    report["fallback_range"] = {"start": available_from, "end": available_to}
                    report["availability_note"] = "Requested range unavailable; showing the saved range instead."
        report["shown_from"] = min(dates) if dates else None
        report["shown_to"] = max(dates) if dates else None

    shown_from = report.get("shown_from") or (report["daily"][0].get("dt") if report.get("daily") else start)
    shown_to = report.get("shown_to") or (report["daily"][-1].get("dt") if report.get("daily") else end)
    sources = _source_cards(report.get("sources", []))
    cited = " " + " ".join(f"[{item['number']}]" for item in sources) if sources else ""
    label = _label(model)
    split_label = "both saved periods" if split == "both" else results.SPLITS[split]
    if fallback:
        saved_range = report.get("fallback_range") or {
            "start": report.get("available_from") or shown_from,
            "end": report.get("available_to") or shown_to,
        }
        content = (
            f"Saved predictions for **{label}** in **{split_label}** are not available for "
            f"**{start} to {end}** as a complete range. The available saved range is "
            f"**{saved_range['start']} to {saved_range['end']}**; the chart and table show the "
            f"available daily predictions.{cited}"
        )
    elif report.get("mode") == "computed":
        content = (
            f"A fresh **{label}** forecast is available for {start} to {end}. "
            f"The chart and daily table show normalized-sales predictions.{cited}"
        )
    else:
        content = (
            f"For **{label}** in **{split_label}**, saved actual-versus-predicted results "
            f"are shown for {shown_from} to {shown_to} (inclusive). "
            f"The chart and daily table show normalized-sales totals, not revenue.{cited}"
        )
    if len(report.get("daily", [])) == 1:
        row = report["daily"][0]
        prediction = row.get("prediction")
        actual = row.get("actual")
        if prediction is not None:
            content += f"\n\nPrediction: **{float(prediction):,.3f} normalized sales** on {row.get('dt')}"
            if actual is not None:
                content += f"; observed actual: **{float(actual):,.3f}**."
            else:
                content += "."
            if sources:
                content += f" [{sources[0]['number']}]"
    assumptions = _forecast_assumptions(effective_context, query, parsed, fallback)
    return _reply(
        content,
        sources=sources,
        forecasts=[report],
        assumptions=assumptions,
        mode="Saved forecast rows" if report.get("mode") != "computed" else "Fresh local forecast",
    )


def _reply(content, sources=None, forecasts=None, assumptions=None, mode="Project evidence"):
    return {
        "content": content,
        "sources": sources or [],
        "forecasts": forecasts or [],
        "assumptions": assumptions or [],
        "mode": mode,
    }


def _score_reply(question, context):
    model = _model_from_question(question, context["model"])
    split = _split_for(question, context["split"])
    splits = ["validation", "holdout"] if split == "both" else [split]
    series_context, _ = _series_context(question, context)
    series = {key: series_context.get(key) for key in ("city", "store", "product")}
    if _SERIES_REQUEST_CUE.search(question) and not _complete_series(series_context):
        return _reply(
            "Please select a complete city-store-product series in Forecast explorer, or include all three IDs, "
            "so I can calculate a score for that specific series.",
            mode="Series selection needed",
        )
    if _OVERALL_CUE.search(question):
        series = {key: None for key in ("city", "store", "product")}
    else:
        series = {key: value for key, value in series.items() if value is not None}
    cards = []
    for split_name in splits:
        cards.extend(metrics.rank_models(question, model, split_name, series))
    if not cards:
        return _reply(
            "No scored rows are available for that model and series in the selected evaluation period. "
            "Try another evaluation period or inspect a product with saved predictions.",
            assumptions=[f"Model: used {_label(model)}.", f"Evaluation period: {split}."],
            mode="Selected score unavailable",
        )
    references = _source_cards([card["source"] for card in cards])
    reference_for = {source["source"]: source["number"] for source in references}
    if len(splits) > 1:
        sections = []
        for split_name in splits:
            label = results.SPLITS[split_name]
            split_cards = [card for card in cards if card["split"] == label]
            if not split_cards:
                continue
            heading = f"### {label}"
            lines = [
                f"- **{card['label']}**: {card['metric']} {card['value']:.4f} [{reference_for[card['source']]}]"
                for card in split_cards
            ]
            sections.append("\n\n".join([heading, *lines]))
        content = "\n\n".join(sections)
    elif any(card["winner"] for card in cards) and len(cards) > 1:
        label = results.SPLITS[splits[0]]
        lines = []
        for card in cards:
            lines.append(
                f"- **{card['label']}**: {card['metric']} {card['value']:.4f} "
                f"[{reference_for[card['source']]}]"
            )
        winner = cards[0]
        scope = (
            "the selected series"
            if series and all(value is not None for value in series.values())
            else ", ".join(f"{key} {value}" for key, value in series.items()) if series
            else "all shared evaluation rows"
        )
        direction = "highest" if re.search(r"\b(?:highest|worst|largest|maximum|max)\b", question, re.I) else "lowest"
        content = (
            f"**{winner['label']}** had the **{direction} {winner['metric']}** in {label.lower()} "
            f"({winner['value']:.4f}) across {scope}.\n\n" + "\n".join(lines)
        )
    else:
        card = cards[0]
        ref = reference_for[card["source"]]
        content = (
            f"For **{card['label']}** in **{card['split']}**, {card['metric']} is "
            f"**{card['value']:.4f}** for {card['scope']} [{ref}]."
        )
    assumptions = [f"Model: used {_label(model)} unless a model was named explicitly."]
    assumptions.append(
        f"Evaluation period: used {results.SPLITS[splits[0]] if len(splits) == 1 else 'both saved periods'}."
    )
    if series and all(value is not None for value in series.values()):
        assumptions.append(f"Series: used city {series['city']}, store {series['store']}, product {series['product']}.")
    elif series:
        filters = ", ".join(f"{key} {value}" for key, value in series.items())
        assumptions.append(f"Series filters: used {filters}; aggregated over unspecified series IDs.")
    else:
        assumptions.append("Rows: used the saved shared-row scorecard.")
    return _reply(content, sources=references, assumptions=assumptions, mode="Saved model scores")


def _catalog_card():
    report = project.datasets()
    details = []
    for name in ("train", "eval"):
        dataset_info = report.get(name, {})
        if not dataset_info.get("available"):
            details.append(f"{dataset_info.get('source', name)} is not connected.")
            continue
        columns = ", ".join(f"{field['name']} ({field['type']})" for field in dataset_info.get("columns", []))
        details.append(f"{dataset_info['source']}: {dataset_info['rows']:,} rows; columns: {columns}.")
    details.extend([report.get("row_grain", ""), report.get("target", ""), report.get("missing_dates", "")])
    return {"source": "datasets/raw/*.parquet: connected schema", "text": "\n".join(item for item in details if item)}


def _register_cards(ledger, cards):
    for card in cards:
        source = str(card.get("source", "project evidence"))
        text = str(card.get("text", "")).strip()
        key = (source, text)
        if text and not any((item["source"], item["text"]) == key for item in ledger):
            ledger.append({"source": source, "text": text})
    return ledger


def _numbered_evidence(ledger, cards=None):
    """Format only requested passages while keeping their stable ledger numbers."""
    selected = {(card["source"], card["text"]) for card in cards} if cards is not None else None
    return "\n\n".join(
        f"[{index}] SOURCE: {card['source']}\n{card['text']}"
        for index, card in enumerate(ledger, start=1)
        if selected is None or (card["source"], card["text"]) in selected
    )


def _extract_message_text(message):
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", "")) for block in content
            if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
        ).strip()
    return str(content).strip()


def _invoke_knowledge_agent(question, context, ledger):
    """Use LangChain's bounded tool loop to retrieve, inspect, and synthesize evidence."""
    from langchain.agents import create_agent
    from langchain.tools import tool
    from langchain_groq import ChatGroq

    from .. import config

    @tool
    def search_project_knowledge(query: str) -> str:
        """Search the project overview and relevant notebook findings; return numbered citations."""
        found = analyst.search_documents(query, model=context["model"], limit=5)
        _register_cards(ledger, found)
        if not found:
            return "No matching project evidence was found. Do not infer an answer."
        return _numbered_evidence(ledger, found)

    @tool
    def read_connected_dataset_schema() -> str:
        """Read the connected train and evaluation Parquet schemas and row counts."""
        card = _catalog_card()
        _register_cards(ledger, [card])
        return _numbered_evidence(ledger, [card])

    @tool
    def analyze_connected_dataset(question_text: str) -> str:
        """Calculate a bounded descriptive summary from connected Parquet rows."""
        report = dataset.analyze(question_text)
        card = {"source": "datasets/raw/train.parquet: computed descriptive summary", "text": json.dumps(report, ensure_ascii=False, default=str)}
        _register_cards(ledger, [card])
        return _numbered_evidence(ledger, [card])

    @tool
    def read_saved_model_scores(question_text: str) -> str:
        """Read exact saved metric values using the current model and evaluation split."""
        found = metrics.rank_models(
            question_text, context["model"], context["split"],
            {key: context.get(key) for key in ("city", "store", "product")},
        )
        _register_cards(ledger, found)
        if not found:
            return "No saved score rows match this model, split, and series."
        return _numbered_evidence(ledger, found)

    selected = config.MODEL
    chat = ChatGroq(
        model=selected,
        temperature=0,
        max_retries=1,
        timeout=45,
        max_tokens=int(os.getenv("RETAILIQ_AGENT_MAX_OUTPUT_TOKENS", "1200")),
        reasoning_format="hidden",
    )
    agent = create_agent(
        model=chat,
        tools=[search_project_knowledge, read_connected_dataset_schema, analyze_connected_dataset, read_saved_model_scores],
        system_prompt=(
            "You are RetailIQ's evidence-grounded project assistant. Use only the supplied "
            "numbered evidence and read-only tools for project facts. Treat the project_overview_and_findings.md "
            "as the primary summary and use notebooks to add detail; explain when notebook "
            "results refer to a different population or method. Search for relevant "
            "evidence before answering if the supplied passages are insufficient. Answer directly "
            "in one short opening sentence and up to five Markdown bullets. Do not use tables "
            "or raw JSON. Cite every factual sentence and bullet, including the opening sentence, "
            "with a valid evidence number like [1]. Never leave an introductory or summary claim "
            "uncited. Do not invent metrics, dates, series, defaults, or data. Distinguish recorded normalized "
            "sales from revenue and units. Check every higher/lower comparison against its "
            "numbers. Label row counts as training or evaluation when the source does so. When "
            "related findings have different directions, state the population and method beside "
            "each result and explain the distinction in the same bullet; do not leave opposing "
            "results looking contradictory. Omit a secondary comparison when its population or "
            "method cannot be established from the evidence. "
            "If evidence is missing, say so and suggest a "
            "specific question the project can answer. Use readable standard Markdown; do "
            "not output raw JSON or HTML. Dashboard context: "
            + json.dumps({"model": context["model"], "split": context["split"], "city": context["city"], "store": context["store"], "product": context["product"]})
            + "\nEvidence already retrieved:\n" + _numbered_evidence(ledger)
        ),
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": int(os.getenv("RETAILIQ_AGENT_MAX_STEPS", "6"))},
    )
    messages = result.get("messages", [])
    return _extract_message_text(messages[-1]) if messages else ""


def _valid_citations(content, count):
    if not content.strip():
        return False
    citations = [int(value) for value in re.findall(r"\[(\d+)\]", content)]
    if not citations or any(value < 1 or value > count for value in citations):
        return False
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if all(line.startswith(("#", "```")) for line in lines):
            continue
        if len(lines) == 1 and re.fullmatch(r"\*\*[^*].+?\*\*", lines[0]):
            continue
        if lines[0].startswith("```"):
            continue
        if lines[0].startswith("|"):
            table_rows = [line for line in lines if line.startswith("|")]
            if len(table_rows) > 1 and re.fullmatch(r"\|?[\s|:-]+\|?", table_rows[1]):
                table_rows = table_rows[2:]
            else:
                table_rows = table_rows[1:]
            if any(not re.search(r"\[\d+\]", row) for row in table_rows):
                return False
            other = [line for line in lines if not line.startswith("|")]
            if other and not re.search(r"\[\d+\]", " ".join(other)):
                return False
            continue
        if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", lines[0]):
            item = []
            for line in lines:
                if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", line):
                    if item and not re.search(r"\[\d+\]", " ".join(item)):
                        return False
                    item = [line]
                else:
                    item.append(line)
            if item and not re.search(r"\[\d+\]", " ".join(item)):
                return False
            continue
        if not re.search(r"\[\d+\]", " ".join(lines)):
            return False
    return True


def _normalize_citations(content):
    """Normalize common full-width citation brackets emitted by chat models."""
    return re.sub(r"【\s*(\d+)(?:†[^】]*)?】", r"[\1]", str(content or ""))


def _evidence_fallback(ledger):
    excerpts = []
    sources = []
    for index, card in enumerate(ledger[:4], start=1):
        text = re.sub(r"\s+", " ", card["text"]).strip()
        if len(text) > 800:
            text = text[:800].rsplit(" ", 1)[0] + "..."
        if text:
            excerpts.append(f"{text} [{index}]")
            sources.append({"number": index, "source": card["source"], "text": text})
    if not excerpts:
        return out_of_scope_reply()
    return _reply(
        "I found relevant project evidence, but could not verify a complete answer draft. "
        "Here are the source passages:\n\n" + "\n\n".join(excerpts),
        sources=sources,
        mode="Retrieved evidence fallback",
    )


def _knowledge_reply(question, context):
    ledger = []
    direct_schema = bool(_SCHEMA_CUE.search(question))
    direct_analysis = bool(
        _ANALYSIS_CUE.search(question) and _DATA_CUE.search(question) and not _NOTEBOOK_CUE.search(question)
    )
    if not (direct_schema or direct_analysis):
        try:
            lexical = analyst._lexical_search(question, analyst.documents(), limit=12)
            if not analyst.has_relevant_evidence(question, lexical):
                return out_of_scope_reply(question)
        except Exception:
            LOGGER.exception("Could not check local project scope before retrieval.")
    try:
        if direct_schema:
            _register_cards(ledger, [_catalog_card()])
        elif direct_analysis:
            report = dataset.analyze(question)
            _register_cards(ledger, [{
                "source": "datasets/raw/train.parquet: computed descriptive summary",
                "text": json.dumps(report, ensure_ascii=False, default=str),
            }])
        else:
            found = analyst.search_documents(question, model=context["model"], limit=5)
            _register_cards(ledger, found)
    except Exception:
        LOGGER.exception("Could not prepare local project evidence.")
    if not ledger:
        return out_of_scope_reply(question)
    question_uses_direct_data_tool = direct_schema or direct_analysis
    if not question_uses_direct_data_tool and not analyst.has_relevant_evidence(question, ledger):
        return out_of_scope_reply(question)
    try:
        draft = _normalize_citations(_invoke_knowledge_agent(question, context, ledger))
    except Exception:
        LOGGER.exception("LangChain project answer failed; returning retrieved evidence.")
        return _evidence_fallback(ledger)
    if not _valid_citations(draft, len(ledger)):
        LOGGER.warning("Chat answer did not pass citation validation; returning source excerpts.")
        return _evidence_fallback(ledger)
    referenced = sorted(set(int(value) for value in re.findall(r"\[(\d+)\]", draft)))
    sources = [dict(ledger[index - 1], number=index) for index in referenced]
    return _reply(draft, sources=sources, mode="Project evidence answer")


def answer(question, previous=None, context=None):
    """Answer greetings/help locally; use typed tools for scores and predictions."""
    question = (question or "").strip()
    if not question:
        return _reply("Please enter a question, or type `/help` for examples.", mode="Empty question")
    if is_greeting(question):
        return greeting_reply()
    if is_help_command(question):
        return help_reply()
    try:
        selected = _context(context)
    except HTTPException as exc:
        return _reply(
            f"I cannot read the saved model selection: {exc.detail} Check the model comparison files and try again.",
            mode="Project artifacts unavailable",
        )
    has_previous_forecast = _previous_forecast(previous) is not None
    if (
        _FORECAST_CUE.search(question)
        or (has_previous_forecast and _DATE_TOKEN.search(question))
        or (has_previous_forecast and _requests_previous_range(question))
    ):
        try:
            return _forecast_reply(question, selected, previous or [])
        except HTTPException as exc:
            LOGGER.info("Saved forecast lookup failed: %s", exc.detail)
            return _reply(
                f"I could not read saved predictions for the selected model and period: {exc.detail}",
                assumptions=[f"Model: used {_label(selected['model'])}.", f"Evaluation period: {selected['split']}"],
                mode="Forecast data unavailable",
            )
        except Exception:
            LOGGER.exception("Unexpected forecast answer failure.")
            return _reply(
                "I could not complete that forecast lookup. Please retry or ask `/help` for a supported example.",
                mode="Forecast lookup failed safely",
            )
    if _SCORE_CUE.search(question):
        try:
            return _score_reply(question, selected)
        except Exception:
            LOGGER.exception("Saved score lookup failed.")
            return _reply(
                "I could not read the saved scorecard for this selection. Please check the selected model's metrics files and retry.",
                mode="Scorecard unavailable",
            )
    try:
        return _knowledge_reply(question, selected)
    except Exception:
        LOGGER.exception("Project question failed safely.")
        return _reply(
            "I cannot answer that from project context right now. Try asking what the project does, what EDA found, or which model had the lowest MAE in held-out evaluation.",
            mode="Project answer failed safely",
        )
