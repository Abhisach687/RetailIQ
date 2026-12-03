"""Project-level summaries built from connected data and saved artifacts."""

import pyarrow.parquet as pq

from ..insights import project_summary
from .. import inference, results
from ..config import PROJECT


def overview(model):
    """Return a data-derived summary for the selected model and project files."""
    return project_summary(model)


def datasets():
    """Describe connected Parquet schemas without loading their row contents."""
    output = {}
    for name in ("train", "eval"):
        relative = f"datasets/raw/{name}.parquet"
        path = PROJECT / relative
        if not path.is_file():
            output[name] = {"source": relative, "available": False}
            continue
        parquet = pq.ParquetFile(path)
        output[name] = {
            "source": relative,
            "available": True,
            "rows": int(parquet.metadata.num_rows),
            "columns": [
                {"name": field.name, "type": str(field.type)}
                for field in parquet.schema_arrow
            ],
        }
    output["row_grain"] = (
        "One product at one store in one city on one date; "
        "city_id, store_id, product_id, and dt identify a row."
    )
    output["target"] = (
        "sale_amount is globally normalized daily sales, not raw units or revenue."
    )
    output["missing_dates"] = "A missing series-date row is unknown, not zero."
    return output


def saved_models():
    """List registered saved-model artifacts and whether local inference is ready."""
    entries = []
    for row in results.scores().drop_duplicates("model").itertuples():
        status = inference.availability(row.model)
        path = inference.artifact(row.model)
        if path is None:
            size_bytes = None
            present = False
        elif path.is_file():
            size_bytes = path.stat().st_size
            present = True
        elif path.is_dir():
            size_bytes = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
            present = True
        else:
            size_bytes = None
            present = False
        entries.append(
            {
                "model": row.model,
                "label": row.label,
                "artifact": status["artifact"],
                "artifact_present": present,
                "artifact_bytes": size_bytes,
                "fresh_forecast_ready": status["ready"],
                "supports_training_fit": status["supports_training_fit"],
                "reason_if_unavailable": status["reason"] or None,
            }
        )
    return {"source": "saved_models/ and src/models/baselines.py", "models": entries}
