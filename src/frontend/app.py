"""Streamlit entry point. Each page answers one question about the forecast study."""


import re
import secrets

import pandas as pd
import streamlit as st

import charts
from client import call, read
from design import banner, step, styles

st.set_page_config(
    page_title="RetailIQ | Forecast studio", page_icon="📊", layout="wide"
)
styles()

LABELS = {
    "mae": "MAE",
    "wape_pct": "WAPE (%)",
    "rmse": "RMSE",
    "mase": "MASE",
    "macro_series_mae": "Series-average MAE",
}
SPLITS = {"validation": "Rolling validation", "holdout": "Held-out evaluation"}
BASELINE_MODELS = ("last_observed", "seasonal_naive_7d", "prior_week_mean")
MODEL_FAMILY_ORDER = (
    "lightgbm",
    "lightgbm_tuned",
    "mlp",
    "mlp_tuned",
    "lstm",
    "lstm_tuned",
    "timesfm3",
)


def model_order(scores, split_label):
    """Order baselines by current saved MAE, then list learned model families."""
    current = scores.loc[scores.split == split_label]
    available = set(current.model.dropna().astype(str))

    # A larger MAE means a baseline made a larger typical error, so it comes first.
    baseline_rows = current.loc[current.model.isin(BASELINE_MODELS)].sort_values(
        "mae", ascending=False, na_position="last", kind="stable"
    )
    baselines = baseline_rows.model.astype(str).tolist()
    baselines.extend(
        model for model in BASELINE_MODELS if model in available and model not in baselines
    )
    families = [model for model in MODEL_FAMILY_ORDER if model in available]
    extra_models = sorted(
        available.difference(BASELINE_MODELS).difference(MODEL_FAMILY_ORDER),
        key=str.casefold,
    )
    return baselines + families + extra_models


def plot(fig, key=None):
    """Render with the app palette and provide Plotly's image download control."""
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={"displaylogo": False, "scrollZoom": False},
    )


def kpis(items):
    """Present related values with stable precision and explicit scope."""
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def format_count(value):
    """Format a data count without disguising an unavailable source as zero."""
    return f"{int(value):,}" if value is not None and pd.notna(value) else "Unavailable"


def reset_child_filters(prefix, parent, hierarchy):
    """Clear lower-level selectors after a parent choice changes."""
    children = hierarchy[hierarchy.index(parent) + 1 :]
    for child in children:
        st.session_state.pop(f"{prefix}_{child}", None)


def overview(rows, selected):
    """Tell the forecast story: data, best saved result, actual versus predicted."""
    summary = read("/summary/" + selected.model)
    training = summary["training"]
    evaluation = summary["evaluation"]
    latest_actual = evaluation.get("last_date") or training.get("last_date") or "available data"
    split_code = "validation" if selected.split == SPLITS["validation"] else "holdout"
    period = summary["splits"][split_code]
    banner(
        "RetailIQ forecast overview",
        "From observed sales to a forecast you can check",
        f"This view follows {selected.split.lower()} results: first see how much data is available, then compare actual sales with the selected model's predictions.",
        f"Training: {training.get('first_date', 'unavailable')} to {training.get('last_date', 'unavailable')} | actual labels through {latest_actual} | {summary['forecast_horizon_days']}-day model horizon",
    )
    shared_rows = selected.rows_scored
    ranked = rows.dropna(subset=["mae"]).sort_values("mae")
    leader = ranked.iloc[0] if not ranked.empty else None

    kpis(
        [
            ("Training observations", format_count(training.get("observations"))),
            ("Training series", format_count(training.get("series"))),
            (f"Rows scored in {selected.split.lower()}", format_count(shared_rows)),
        ]
    )
    if leader is not None:
        with st.container(border=True):
            st.caption(f"Best saved model on {selected.split.lower()} (lower MAE is better)")
            st.subheader(leader.label)
            st.metric("MAE (normalized sales)", f"{leader.mae:.4f}")
            st.caption(
                f"Calculated over {format_count(leader.rows_scored)} shared forecast rows. "
                "MAE describes the typical absolute prediction miss; it is not revenue."
            )
    else:
        st.info(f"No saved MAE is available for {selected.split.lower()}.")

    st.subheader(f"What happened during {selected.split.lower()}?")
    st.caption(
        f"This chart shows the selected model, {selected.label}, from "
        f"{period['first_date']} through {period['last_date']}. Each point adds "
        "normalized product sales for rows with both an actual value and a saved prediction."
    )
    report = call(
        "/forecast/range",
        "POST",
        json={
            "model": selected.model,
            "split": split_code,
            "start": period["first_date"],
            "end": period["last_date"],
        },
    )
    daily = pd.DataFrame(report["daily"])
    if daily.empty:
        st.info("No rows have both actual values and predictions in this saved period.")
    else:
        plot(charts.trend(daily))
        paired = daily.dropna(subset=["actual", "prediction"])
        number_of_days = (
            pd.Timestamp(period["last_date"]) - pd.Timestamp(period["first_date"])
        ).days + 1
        kpis(
            [
                ("Days compared", f"{len(paired):,} / {number_of_days:,}"),
                ("Product-days scored", f"{report.get('scored_rows', 0):,}"),
                (
                    "Average product-day miss",
                    f"{report['row_mae']:.4f}"
                    if report.get("row_mae") is not None
                    else "Unavailable",
                ),
            ]
        )
        st.caption(
            "These totals use normalized sales, not dollars or units. Missing actual labels are left out rather than counted as zero."
        )

    st.markdown(
        "Saved evaluation predictions test dates the model did not train on. "
        "The training-fit line in Forecast explorer is in-sample, so use the saved validation and held-out periods to judge prediction quality."
    )

    diag = read(f"/models/{selected.model}/diagnostics")
    with st.container(border=True):
        st.subheader(f"How does {selected.label}'s error change with forecast distance?")
        st.caption("This chart uses rolling validation only. It shows whether later forecast days tend to be harder to predict.")
        horizon = pd.DataFrame(diag["horizon"])
        if horizon.empty:
            st.info("No saved forecast-day diagnostic is available for this model.")
        else:
            plot(charts.horizon(horizon))
            hardest_day = horizon.loc[horizon.mae.idxmax()]
            if pd.notna(hardest_day.mae):
                st.write(
                    f"The largest average miss was on forecast day {int(hardest_day.horizon_day)} "
                    f"(MAE {hardest_day.mae:.4f} normalized sales)."
                )

    st.subheader("Where to go next")
    a, b = st.columns(2, gap="medium")
    with a:
        step("01 · inspect one series", "Forecast explorer", "Choose a product with observed history and follow its actual sales, training fit, and saved forecasts across dates.")
    with b:
        step("02 · compare models", "Model comparison", "Rank the available models on shared forecast rows, then check actual and predicted totals over a date range.")


def comparison(rows, selected):
    """Compare model accuracy, a real date range, and how errors grow by lead time."""
    metric = st.session_state.get("rank_metric", "mae")
    leader = rows.sort_values(metric).iloc[0]
    banner(
        "Model comparison · " + selected.split,
        f"{leader.label} has the smallest {LABELS[metric]}",
        f"Its {LABELS[metric]} is {leader[metric]:.4f} across {leader.rows_scored:,} shared forecast rows. Change the date range or metric to inspect a different part of the evaluation.",
        "Use rolling validation to compare · use held-out evaluation as a final check",
    )
    kpis(
        [
            (f"{selected.label} · MAE", f"{selected.mae:.4f}"),
            ("Weighted absolute error", f"{selected.wape_pct:.2f}%"),
            ("Root mean square error", f"{selected.rmse:.4f}"),
            ("Forecast coverage", f"{selected.source_finite_coverage_pct:.1f}%"),
        ]
    )
    split_code = "validation" if selected.split == SPLITS["validation"] else "holdout"
    bounds = read(f"/models/{selected.model}/dates", split=split_code)
    first, last = pd.Timestamp(bounds["start"]).date(), pd.Timestamp(bounds["end"]).date()
    selected_dates = st.date_input(
        "Evaluation date range (inclusive)",
        value=(first, last),
        min_value=first,
        max_value=last,
        key=f"comparison_dates_{selected.model}_{split_code}",
        help="The chart sums normalized actual and predicted sales over scored series on each date.",
    )
    if len(selected_dates) == 2:
        start, end = selected_dates
        report = call(
            "/forecast/range",
            "POST",
            json={"model": selected.model, "split": split_code, "start": str(start), "end": str(end)},
        )
        daily = pd.DataFrame(report["daily"])
        st.subheader("What the selected model predicted across this date range")
        if daily.empty:
            st.info("No complete actual-and-prediction pairs are available in this range.")
        else:
            plot(charts.trend(daily))
            paired = daily.dropna(subset=["actual", "prediction"])
            kpis(
                [
                    ("Dates with paired values", f"{len(paired)} / {(end - start).days + 1}"),
                    ("Scored series-days", f"{report.get('scored_rows', 0):,}"),
                    ("Average absolute miss", f"{report.get('row_mae', float('nan')):.3f}"),
                ]
            )
            st.caption("Daily totals sum normalized product-level sales over rows that have both an observed value and a prediction. They are not units sold or revenue.")
            with st.expander("Inspect daily totals or download this date range"):
                st.dataframe(daily, hide_index=True)
                st.download_button(
                    "Download daily comparison CSV",
                    daily.to_csv(index=False),
                    f"retailiq-{selected.model}-{split_code}-daily.csv",
                    "text/csv",
                )
    diag = read(f"/models/{selected.model}/diagnostics")
    a, b = st.columns([1.4, 1], gap="large")
    with a.container(border=True):
        st.subheader("Model leaderboard")
        st.selectbox("Rank by", LABELS, format_func=LABELS.get, key="rank_metric")
        plot(charts.ranking(rows, metric, LABELS[metric], selected.model))
        st.caption("Lower is better. Violet marks the selected model. Compare only within the same evaluation period.")
    with b.container(border=True):
        st.subheader("Error by forecast day")
        st.caption(f"{selected.label} · rolling validation · lower is better")
        horizon = pd.DataFrame(diag["horizon"])
        plot(charts.horizon(horizon))
        worst = horizon.loc[horizon.mae.idxmax()]
        st.write(
            f"Day {int(worst.horizon_day)} had the largest average miss at {worst.mae:.3f} normalized sales."
        )
    with st.expander("Detailed scores, downloads and model settings"):
        st.caption("The charts above are the main comparison. Use these details to check or export the underlying results.")
        score_table = rows.sort_values(metric)[
            [
                "model",
                "label",
                *LABELS,
                "rows_scored",
                "series_scored",
                "source_finite_coverage_pct",
                "mase_coverage_pct",
            ]
        ].rename(columns=LABELS)
        st.dataframe(score_table, hide_index=True)
        st.download_button(
            "Download model scores CSV",
            score_table.to_csv(index=False),
            f"retailiq-{split_code}-model-scores.csv",
            "text/csv",
        )
        fold_table = pd.DataFrame(diag["weeks"])[
            ["fold_origin", "rows_scored", "mae", "wape_pct"]
        ]
        st.dataframe(fold_table, hide_index=True)
        st.download_button(
            "Download selected model's fold results CSV",
            fold_table.to_csv(index=False),
            f"retailiq-{selected.model}-validation-folds.csv",
            "text/csv",
        )
        st.json(diag["parameters"], expanded=False)


def explorer(context, selected):
    """Compare a product's recorded sales with its training fit and forecasts."""
    banner(
        "Forecast explorer | " + selected.label,
        "Follow one product from training into evaluation",
        "The solid line is what happened. The blue dotted line is the model's fit on training history. Purple and orange lines are forecasts saved for later validation and the held-out week.",
        "Training fit is in-sample; validation and held-out forecasts are out-of-sample",
    )
    view = st.segmented_control(
        "What would you like to inspect?",
        ["Full series history", "One evaluation week", "Run a fresh forecast"],
        default="Full series history",
    )
    status = read("/runtime/" + selected.model)
    if view == "Run a fresh forecast" and not status["training_data"]:
        st.info("Connect datasets/raw/train.parquet before running a new forecast.")
        return

    use_actual_catalog = view in {"Full series history", "Run a fresh forecast"} and status["training_data"]

    if use_actual_catalog:
        source = "evaluation" if view == "Run a fresh forecast" else "training"
        prefix = f"series_{source}"
        hierarchy = ("city", "store", "product")
        picked = {}
        for column, field in zip(st.columns(3), hierarchy):
            choices = read("/series/options", source=source, **picked)
            if not choices:
                if source == "evaluation":
                    st.info(
                        "No series with observed evaluation actuals are available. "
                        "Connect datasets/raw/eval.parquet to compare this forecast with what happened."
                    )
                else:
                    st.info("No series with recorded training actuals match this selection.")
                return
            picked[field] = column.selectbox(
                field.title(),
                choices,
                key=f"{prefix}_{field}",
                on_change=reset_child_filters,
                args=(prefix, field, hierarchy),
            )
        if source == "evaluation":
            st.caption(
                "Fresh forecasts are offered only for products with observed evaluation actuals, "
                "so the predicted values can be checked against recorded outcomes."
            )
        else:
            st.caption("Every listed city, store and product has at least one recorded training actual.")
        context.update(picked)
        context["origin"] = status["cutoff"]
    else:
        hierarchy = ("origin", "city", "store", "product")
        prefix = f"archive_{selected.model}_{context['split']}"
        labels = ("Forecast origin", "City", "Store", "Product")
        for column, field, label in zip(st.columns(4), hierarchy, labels):
            choices = read("/options", **context)
            if not choices:
                st.info(
                    f"No saved {selected.split.lower()} forecasts with actual observations match this selection."
                )
                return
            context[field] = column.selectbox(
                label,
                choices,
                key=f"{prefix}_{field}",
                on_change=reset_child_filters,
                args=(prefix, field, hierarchy),
            )

    st.session_state.last_series = context.copy()
    selection = {key: context[key] for key in ("model", "city", "store", "product")}

    if view == "Run a fresh forecast":
        st.subheader(f"Run {selected.label} after the training cutoff")
        if not status["ready"]:
            st.info(status["reason"] + " Install the runtime requirements and connect the saved model artifact.")
            return
        cutoff = pd.Timestamp(status["cutoff"])
        st.write(
            f"The selected model will use observed history through {cutoff.date()} for product {context['product']} at store {context['store']}."
        )
        horizon = int(status["horizon_days"])
        length = int(st.slider("Forecast days", 1, horizon, horizon))
        query = {
            **selection,
            "start": str((cutoff + pd.Timedelta(days=1)).date()),
            "end": str((cutoff + pd.Timedelta(days=length)).date()),
        }
        key = tuple(query.items())
        if st.button("Generate forecast", type="primary"):
            with st.spinner("Loading historical features and running the saved model..."):
                st.session_state.live_result = (key, call("/predict", "POST", json=query))
        cached = st.session_state.get("live_result")
        if cached and cached[0] == key:
            result = cached[1]
            forecast_frame = pd.DataFrame(result["daily"])
            plot(charts.trend(forecast_frame))
            st.caption("Computed from " + ", ".join(result["sources"]))
            actual_days = (
                int(forecast_frame.actual.notna().sum())
                if "actual" in forecast_frame
                else 0
            )
            if actual_days < len(forecast_frame):
                st.info(
                    f"Observed actual sales are available for {actual_days} of "
                    f"{len(forecast_frame)} forecast days. Blank dates have no recorded evaluation label."
                )
            with st.expander("Inspect daily forecast values or download CSV"):
                st.dataframe(forecast_frame, hide_index=True)
                st.download_button(
                    "Download fresh forecast CSV",
                    forecast_frame.to_csv(index=False),
                    f"retailiq-{selected.model}-fresh-forecast.csv",
                    "text/csv",
                )
        return

    if view == "Full series history":
        st.caption(
            "The series picker requires at least one actual training observation. "
            "Validation and held-out forecasts appear only when that series has saved predictions and actual labels in that period."
        )
        can_fit = status["ready"] and status["supports_training_fit"]
        fitted = st.toggle(
            "Show the saved model's training fit",
            value=can_fit,
            disabled=not can_fit,
            help="This is an in-sample fit: it helps show what the model learned, but it is not used as a fair model score.",
        )
        with st.spinner("Loading observed history and saved evaluation forecasts..."):
            response = read("/history", **selection, fitted=fitted and can_fit)
        frame = pd.DataFrame(response["rows"])
        if frame.empty:
            st.warning("No history is available for this series.")
            return
        frame["dt"] = pd.to_datetime(frame.dt)
        first, last = frame.dt.min().date(), frame.dt.max().date()
        selected_dates = st.date_input(
            "Visible date range (inclusive)",
            value=(first, last),
            min_value=first,
            max_value=last,
            key=f"history_dates_{context['city']}_{context['store']}_{context['product']}_{selected.model}",
            help="Choose the dates you want in the chart. The Plotly navigator below also lets you zoom in and out.",
        )
        if len(selected_dates) == 2:
            start, end = selected_dates
            visible = frame[frame.dt.dt.date.between(start, end)].copy()
        else:
            visible = frame.copy()
        if visible.empty:
            st.info("No rows fall inside this date range.")
            return
        evaluation_column = (
            "validation"
            if selected.split == SPLITS["validation"]
            else "holdout"
        )
        forecast_days = visible.get(evaluation_column, pd.Series(dtype=float))
        actual_days = visible.get("actual", pd.Series(dtype=float))
        paired_days = forecast_days.notna() & actual_days.notna()
        if paired_days.sum() == 0:
            if forecast_days.notna().any():
                st.info(
                    f"This product has {selected.split.lower()} forecasts, but no observed actual "
                    "labels in the selected dates. The model line is shown without an actual comparison."
                )
            else:
                st.info(
                    f"This product has training actuals, but no saved {selected.split.lower()} "
                    "forecast. It is outside that period's scored series."
                )
        counts = [
            ("Observed actual dates", f"{int(visible.actual.notna().sum()):,}"),
            ("Training-fit predictions", f"{int(visible.get('fitted', pd.Series(dtype=float)).notna().sum()):,}"),
            ("Rolling validation dates", f"{int(visible.get('validation', pd.Series(dtype=float)).notna().sum()):,}"),
            ("Held-out evaluation dates", f"{int(visible.get('holdout', pd.Series(dtype=float)).notna().sum()):,}"),
        ]
        kpis(counts)
        with st.container(border=True):
            st.subheader("Actual sales and model predictions by date")
            plot(charts.trend(visible, long=True))
        st.markdown(
            '<div class="phase-note"><b>How to read it:</b> a close in-sample fit shows how well the model follows dates it learned from. Use the purple validation and orange held-out forecasts to judge how well it predicts later dates.</div>',
            unsafe_allow_html=True,
        )
        if not response["training_data"]:
            st.info("Only saved evaluation predictions are available. Connect datasets/raw/train.parquet to add earlier actual sales and training fits.")
        elif not can_fit:
            st.caption("This model does not have a row-by-row training fit. Its actual history and saved validation/held-out forecasts are still shown.")
        with st.expander("Inspect values or download this date range"):
            output = visible.copy()
            output["dt"] = output.dt.dt.strftime("%Y-%m-%d")
            st.dataframe(output, hide_index=True)
            st.download_button("Download history CSV", output.to_csv(index=False), "retailiq-history.csv", "text/csv")
        return

    forecast_frame = pd.DataFrame(read("/forecast", **context))
    paired = forecast_frame.dropna(subset=["actual", "prediction"])
    st.subheader("One saved evaluation week")
    st.caption(
        f"Showing {selected.split.lower()} forecasts only for series with observed actual labels."
    )
    plot(charts.trend(forecast_frame))
    if not paired.empty:
        kpis(
            [
                ("Series MAE", f"{paired.error.abs().mean():.3f} normalized sales"),
                ("Mean signed error", f"{paired.error.mean():+.3f}"),
                ("Scored days", f"{len(paired)} / {len(forecast_frame)}"),
            ]
        )
        st.caption("Positive signed error means the forecast was above actual sales; negative means it was below.")
        st.subheader("How far off was the forecast each day?")
        plot(charts.bars(forecast_frame.dt.str.slice(5), forecast_frame.error, "Forecast minus actual", True))
    with st.expander("Daily values and CSV download"):
        st.dataframe(forecast_frame, hide_index=True)
        st.download_button("Download forecast CSV", forecast_frame.to_csv(index=False), "forecast-week.csv", "text/csv")


def render_chat_turn(message, key):
    """Render assistant Markdown, evidence links, and forecast visuals safely."""
    content = str(message.get("content", "")).strip()
    if content:
        st.markdown(content, unsafe_allow_html=False)
    assumptions = message.get("assumptions") or []
    if assumptions:
        st.caption("Assumptions used")
        for item in assumptions:
            st.markdown(f"- {item}", unsafe_allow_html=False)
    for index, report in enumerate(message.get("forecasts") or []):
        daily = report.get("daily") or []
        if not daily:
            continue
        frame = pd.DataFrame(daily)
        if "split" in frame and frame.split.nunique() > 1:
            predictions = frame.pivot_table(index="dt", columns="split", values="prediction", aggfunc="first").reset_index()
            actuals = frame.groupby("dt", as_index=False).agg(actual=("actual", "first"))
            frame = actuals.merge(predictions, on="dt", how="outer").sort_values("dt")
        st.subheader("Actual vs predicted")
        plot(charts.trend(frame), key=f"chat-{key}-{index}")
        with st.expander("Daily forecast values and CSV download"):
            st.dataframe(frame, hide_index=True)
            model_id = report.get("query", {}).get("model", "retailiq")
            st.download_button(
                "Download forecast CSV",
                frame.to_csv(index=False),
                f"retailiq-{model_id}-forecast.csv",
                "text/csv",
                key=f"chat-download-{key}-{index}",
            )
    sources = message.get("sources") or []
    if sources:
        with st.expander("Sources"):
            for source in sources:
                number = source.get("number", "")
                st.markdown(f"**[{number}] {source.get('source', 'Project evidence')}**", unsafe_allow_html=False)
                details = str(source.get("text", "")).strip()
                if details and details != "Saved project artifact used for this result.":
                    st.markdown(details, unsafe_allow_html=False)


def conversation(context):
    """Show saved conversations and submit questions with the active dashboard scope."""
    banner(
        "Project chat | Groq",
        "Ask the forecasting workspace",
        "Ask about the project, dataset and notebooks, saved model results, or predictions. Answers use local evidence and cite their sources.",
    )
    series = st.session_state.get("last_series", {})
    if series and all(series.get(key) is not None for key in ("city", "store", "product")):
        context.update({key: series[key] for key in ("city", "store", "product")})
        st.caption(
            f"Using selected series | city {context['city']} | store {context['store']} | product {context['product']}"
        )
    else:
        st.caption("Using the selected model and evaluation period. Open Forecast explorer to attach a specific series.")
    st.caption(f"Model: {context['model']} | Evaluation period: {SPLITS[context['split']]}")

    if "workspace" not in st.session_state:
        st.session_state.workspace = secrets.token_hex(32)
    with st.expander("Save or restore your private chat workspace"):
        st.caption("Keep this recovery key somewhere private to restore the conversations in another browser session.")
        st.code(st.session_state.workspace, language=None)
        restore_key = st.text_input("Restore with a saved key", type="password", key="workspace_restore")
        if st.button("Restore workspace"):
            if re.fullmatch(r"[0-9a-f]{64}", restore_key):
                st.session_state.workspace = restore_key
                st.session_state.pop("thread", None)
                st.session_state.pop("thread_selector", None)
                st.session_state.pop("chat_history_cache", None)
                st.rerun()
            st.error("Enter a 64-character recovery key.")

    threads = call("/chats")
    thread_names = {thread["id"]: thread["title"] for thread in threads}
    new_col, selector_col, delete_col = st.columns([1, 3, 1])
    with new_col:
        if st.button("New chat", width="stretch"):
            st.session_state.thread = call("/chats", "POST")["id"]
            st.session_state.pop("thread_selector", None)
            st.rerun()
    thread = None
    if thread_names:
        default_thread = st.session_state.get("thread")
        if default_thread not in thread_names:
            default_thread = next(iter(thread_names))
        with selector_col:
            thread = st.selectbox(
                "Conversation", list(thread_names), index=list(thread_names).index(default_thread),
                format_func=thread_names.get, key="thread_selector",
            )
        st.session_state.thread = thread
        with delete_col:
            if st.button(
                "Delete history",
                help="Delete this conversation, its messages, and saved forecast memory",
            ):
                call("/chats/" + thread, "DELETE")
                st.session_state.get("chat_history_cache", {}).pop(thread, None)
                st.session_state.pop("thread", None)
                st.session_state.pop("thread_selector", None)
                st.rerun()
        history_cache = st.session_state.setdefault("chat_history_cache", {})
        if thread not in history_cache:
            history_cache[thread] = call("/chats/" + thread, params={"limit": 40})
        page = history_cache[thread]
        if page.get("has_older") and page.get("first_id") is not None:
            if st.button("Load earlier history", key=f"load-history-{thread}"):
                earlier = call(
                    "/chats/" + thread,
                    params={"before": page["first_id"], "limit": 40},
                )
                page["messages"] = earlier.get("messages", []) + page.get("messages", [])
                page["first_id"] = earlier.get("first_id")
                page["has_older"] = earlier.get("has_older", False)
                st.rerun()
        for number, message in enumerate(page.get("messages", [])):
            with st.chat_message(message.get("role", "assistant")):
                if message.get("role") == "assistant":
                    render_chat_turn(message, f"{thread}-{number}")
                else:
                    st.markdown(str(message.get("content", "")), unsafe_allow_html=False)
    else:
        st.markdown("### Start with the project")
        examples = [
            ("Project overview", "What does this project do?"),
            ("Notebook findings", "What did EDA find about missing dates and stockouts?"),
            ("Saved model results", "Which model had the lowest MAE in held-out evaluation?"),
        ]
        example_columns = st.columns(3)
        for column, (title, prompt) in zip(example_columns, examples):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                st.write(prompt)
    with st.expander("What can I ask?"):
        st.markdown(
            "Try `/help` for supported questions and defaults. For forecast questions, "
            "the sidebar model and evaluation period apply unless you specify another scope.",
            unsafe_allow_html=False,
        )
    question = st.chat_input("Ask RetailIQ...", max_chars=5000)
    if question:
        if thread is None:
            thread = call("/chats", "POST")["id"]
            st.session_state.thread = thread
        with st.spinner("Checking project evidence and saved forecasts..."):
            call(
                f"/chats/{thread}/messages",
                "POST",
                json={"question": question, "context": context},
            )
        st.session_state.get("chat_history_cache", {}).pop(thread, None)
        st.rerun()

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="mark"></span>RetailIQ</div>',
        unsafe_allow_html=True,
    )
    st.caption("Retail forecasting studio")
    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Forecast explorer",
            "Model comparison",
            "Project chat",
        ],
    )
    st.divider()
    scores = pd.DataFrame(read("/models"))
    if scores.empty:
        st.error("No model scorecards are connected. Add the generated files under metrics/ and retry.")
        st.stop()
    names = scores.drop_duplicates("model").set_index("model").label.to_dict()
    split = st.radio("Evaluation period", SPLITS, format_func=SPLITS.get)
    rows = scores[scores.split == SPLITS[split]]
    if rows.empty:
        st.error(f"No saved model scores are available for {SPLITS[split].lower()}.")
        st.stop()
    ordered_models = model_order(scores, SPLITS[split])
    if not ordered_models:
        st.error("No models have scorecards for this evaluation period.")
        st.stop()
    ranked_models = rows.dropna(subset=["mae"]).sort_values("mae")
    default_model = (
        ranked_models.iloc[0].model
        if not ranked_models.empty
        else ordered_models[0]
    )
    def model_option(model_id):
        """Mark the first three choices clearly as simple baseline references."""
        label = names.get(model_id, model_id)
        return f"Baseline: {label}" if model_id in BASELINE_MODELS else label

    model = st.selectbox(
        "Model",
        ordered_models,
        index=ordered_models.index(default_model),
        format_func=model_option,
        help="The three baselines are ordered from highest MAE (worst) to lowest MAE (best) for this evaluation period. Other model families follow LightGBM, MLP, LSTM, then TimesFM3.",
    )
    st.caption("FreshRetailNet-LT · model artifacts and saved forecasts")
context = {"model": model, "split": split}
selected = rows[rows.model == model].iloc[0]
if page == "Overview":
    overview(rows, selected)
elif page == "Model comparison":
    comparison(rows, selected)
elif page == "Forecast explorer":
    explorer(context, selected)
else:
    conversation(context)
