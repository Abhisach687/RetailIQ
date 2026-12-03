"""Resolve configuration relative to the app so terminal working directories may differ."""

import os
from pathlib import Path

from dotenv import dotenv_values

APP = Path(__file__).resolve().parents[1]


def read_env(path):
    """Fill missing process variables from a UTF-8 or Windows UTF-8-BOM file."""
    if path.is_file():
        for key, value in dotenv_values(path, encoding="utf-8-sig").items():
            if value and not os.environ.get(key, "").strip():
                os.environ[key] = value.strip()


for path in [
    Path(os.getenv("RETAILIQ_ENV_FILE") or APP / ".env"),
    APP / ".env",
    APP / "backend/.env",
    Path.cwd() / ".env",
    APP.parent / ".env",
]:
    read_env(path)


def project_root():
    """Locate the local RetailIQ repository containing the user's model artifacts."""
    explicit = os.getenv("RETAILIQ_PROJECT")
    if explicit:
        root = Path(explicit).expanduser()
        return (APP / root).resolve() if not root.is_absolute() else root
    return next(
        (
            p
            for p in (APP, APP.parent, Path.cwd())
            if (p / "saved_models").is_dir()
            or (p / "datasets/raw/train.parquet").is_file()
        ),
        APP,
    )


PROJECT = project_root()
read_env(PROJECT / ".env")
MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
