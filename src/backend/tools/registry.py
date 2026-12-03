"""Allow-listed tool registry used by the assistant agent.

Tools are ordinary Python functions, not arbitrary code execution. Each entry
has a small description so both the application and future contributors can see
what the assistant is allowed to ask the backend to do.
"""

from . import dataset, evidence, forecasts, metrics, project

_TOOLS = {
    "archive_forecast": forecasts.archive,
    "run_forecast": forecasts.predict,
    "series_week": forecasts.series_week,
    "series_history": forecasts.series_history,
    "model_scores": metrics.rank_models,
    "search_evidence": evidence.search_project,
    "project_overview": project.overview,
    "dataset_catalog": project.datasets,
    "dataset_analysis": dataset.analyze,
    "saved_model_catalog": project.saved_models,
}

_DESCRIPTIONS = {
    "archive_forecast": "Read saved forecasts and actuals for an inclusive date range.",
    "run_forecast": "Run an installed local model for its supported forecast window.",
    "series_week": "Read one series' saved forecast window.",
    "series_history": "Read one series' training actuals, available training fit, and saved evaluation predictions.",
    "model_scores": "Compare models using the project's shared evaluation rows.",
    "search_evidence": "Hybrid-search indexed notebook and project prose using local embeddings and keyword relevance.",
    "project_overview": "Read data-derived training, evaluation, and saved-model coverage.",
    "dataset_catalog": "Read connected Parquet schemas, row counts, row grain, and target meaning.",
    "dataset_analysis": "Calculate read-only normalized-target summaries by date, weekday, hour, activity, holiday, city, store, product, category, recorded stockout, or selected numeric-feature correlation, with optional date and ID filters.",
    "saved_model_catalog": "List saved model artifacts and local fresh-forecast readiness.",
}


def catalog():
    """Return safe, human-readable tool descriptions for documentation."""
    return [{"name": name, "description": description} for name, description in _DESCRIPTIONS.items()]


def call(name, **arguments):
    """Run one named tool from the allow-list and reject unknown operations."""
    try:
        function = _TOOLS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown RetailIQ tool: {name}") from exc
    return function(**arguments)
