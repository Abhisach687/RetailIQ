"""Structured response formats supported by Groq's GPT-OSS models."""


def object_schema(fields):
    """Strict JSON schemas require a complete, closed list of fields."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": fields,
        "required": list(fields),
    }


QUERY = object_schema(
    {
        "model": {"type": "string"},
        "operation": {"type": "string", "enum": ["predict", "archive"]},
        "start": {"type": ["string", "null"]},
        "end": {"type": ["string", "null"]},
        "city": {"type": ["integer", "null"]},
        "store": {"type": ["integer", "null"]},
        "product": {"type": ["integer", "null"]},
        "split": {"type": "string", "enum": ["both", "validation", "holdout"]},
    }
)
PLAN = object_schema(
    {
        "queries": {"type": "array", "items": QUERY},
        "search": {"type": "string"},
    }
)
ANSWER = object_schema({"answer": {"type": "string"}})
CHECK = object_schema({"ok": {"type": "boolean"}})
HELP = object_schema(
    {
        "overview": {"type": "string"},
        "examples": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    }
)


def response_format(model, kind):
    """Keep other user-selected Groq models on the general JSON object format."""
    if model not in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": kind,
            "strict": True,
            "schema": {
                "forecast_plan": PLAN,
                "cited_answer": ANSWER,
                "connection_check": CHECK,
                "project_help": HELP,
            }[kind],
        },
    }
