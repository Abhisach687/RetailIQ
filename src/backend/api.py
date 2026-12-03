"""FastAPI endpoints for analytics, forecasts, and private chat workspaces."""

import hashlib
import json
import logging
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from . import results
from .agents.forecast_agent import answer as agent_answer
from .insights import project_summary
from .range_forecast import RangeQuery, lookup
from .tools import catalog as tool_catalog

LOGGER = logging.getLogger(__name__)
DB = Path(os.getenv("CHAT_DB", "state/chat.sqlite3"))
Split = Literal["validation", "holdout"]
SeriesSource = Literal["training", "evaluation"]

app = FastAPI(
    title="RetailIQ Analytics API",
    version="1.0",
    description=(
        "Read-only forecasting analytics, local model inference, and "
        "evidence-grounded project chat. Open /docs for the interactive API reference."
    ),
    openapi_tags=[
        {"name": "overview", "description": "Service status, scorecards, and connected data."},
        {"name": "forecasts", "description": "Saved predictions and local date-range analysis."},
        {"name": "chat", "description": "Private conversations with local project evidence."},
    ],
)


@contextmanager
def connection():
    """Open a short SQLite transaction and ensure the chat schema exists."""
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        with con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS chats(
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS turns(
                    id INTEGER PRIMARY KEY,
                    chat TEXT REFERENCES chats(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_memory(
                    chat TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE,
                    last_forecast TEXT NOT NULL,
                    updated TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS turns_chat ON turns(chat, id);
                """
            )
            yield con
    finally:
        con.close()


def owner(authorization: str = Header(default="")):
    """Hash the recovery key so the raw private workspace token is never stored."""
    if not re.fullmatch(r"Bearer [0-9a-f]{64}", authorization):
        raise HTTPException(401, "A workspace recovery key is required.")
    return hashlib.sha256(authorization[7:].encode()).hexdigest()


def check(con, chat, user):
    if not con.execute("SELECT 1 FROM chats WHERE id=? AND owner=?", (chat, user)).fetchone():
        raise HTTPException(404, "Conversation unavailable.")


def read_history(con, chat, limit=40, before=None):
    """Read recent turns in chronological order for display and follow-up context."""
    rows = list(con.execute(
        "SELECT * FROM turns WHERE chat=? AND (? IS NULL OR id<?) ORDER BY id DESC LIMIT ?",
        (chat, before, before, limit),
    ))
    messages = []
    for row in reversed(rows):
        messages.append({"role": "user", "content": row["question"]})
        try:
            answer = json.loads(row["answer"])
        except (TypeError, ValueError):
            answer = {"content": "This saved answer could not be read.", "sources": [], "forecasts": [], "assumptions": []}
        messages.append({"role": "assistant", **answer})
    first_id = rows[-1]["id"] if rows else None
    has_older = bool(
        first_id is not None
        and con.execute("SELECT 1 FROM turns WHERE chat=? AND id<? LIMIT 1", (chat, first_id)).fetchone()
    )
    return {
        "messages": messages,
        "first_id": first_id,
        "last_id": rows[0]["id"] if rows else 0,
        "has_older": has_older,
    }


def compact_forecast_memory(reply):
    """Keep only the last forecast's scope and date suggestions for follow-ups."""
    return {
        "content": reply.get("content", ""),
        "forecasts": [{
            key: report[key]
            for key in ("query", "available_from", "available_to", "fallback_range")
            if key in report
        } for report in reply.get("forecasts", [])],
    }


class Context(BaseModel):
    """Current sidebar model, evaluation split, and optional selected series."""

    model: str | None = None
    split: Split = "validation"
    city: int | None = None
    store: int | None = None
    product: int | None = None


class Prompt(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    context: Context = Field(default_factory=Context)


@app.get("/health", tags=["overview"])
def health():
    from .inference import inference_device

    return {
        "models": int(results.scores().model.nunique()),
        "torch_inference_device": inference_device().type,
    }


@app.get("/tools", tags=["overview"])
def available_tools():
    """List bounded, read-only operations used by the assistant."""
    return tool_catalog()


@app.get("/summary/{model}", tags=["overview"])
def project_overview(model: str):
    results.model_dir(model)
    return project_summary(model)


@app.get("/models", tags=["overview"])
def models():
    return results.records(results.scores())


@app.get("/models/{model}/diagnostics", tags=["overview"])
def diagnostics(model: str):
    return results.diagnostics(model)


@app.get("/models/{model}/dates", tags=["overview"])
def model_dates(model: str, split: Split):
    frame = results.predictions(model, split)
    return {"start": str(frame.dt.min()), "end": str(frame.dt.max())}


@app.get("/options", tags=["forecasts"])
def options(model: str, split: Split, origin: str | None = None, city: int | None = None, store: int | None = None):
    frame = results.selection(model, split, origin, city, store)
    if "actual" not in frame.columns:
        return []
    frame = frame.loc[frame.actual.notna()]
    field = "fold_origin" if origin is None else "city_id" if city is None else "store_id" if store is None else "product_id"
    return sorted(frame[field].drop_duplicates().tolist())


@app.get("/forecast", tags=["forecasts"])
def forecast(model: str, split: Split, origin: str, city: int, store: int, product: int):
    return results.forecast(model, split, origin, city, store, product)


@app.post("/forecast/range", tags=["forecasts"])
def forecast_range(query: RangeQuery):
    return lookup(query)


@app.get("/runtime/{model}", tags=["overview"])
def runtime(model: str):
    from . import config, inference

    return {
        **inference.availability(model),
        "cutoff": inference.cutoff(),
        "horizon_days": results.horizon_days(model),
        "groq_model": config.MODEL,
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


@app.get("/history", tags=["forecasts"])
def history_curve(model: str, city: int, store: int, product: int, fitted: bool = False):
    from .inference import timeline

    return timeline(model, city, store, product, fitted)


@app.post("/predict", tags=["forecasts"])
def predict(query: RangeQuery):
    from .inference import run

    return run(query)


@app.get("/series/options", tags=["forecasts"])
def series_options(source: SeriesSource = "training", city: int | None = None, store: int | None = None):
    from .inference import series_catalog

    if store is not None and city is None:
        raise HTTPException(422, "Choose a city before choosing a store.")
    rows = series_catalog(source)
    if city is None:
        return sorted(rows.city_id.unique().tolist())
    rows = rows[rows.city_id == city]
    if store is None:
        return sorted(rows.store_id.unique().tolist())
    return sorted(rows.loc[rows.store_id == store, "product_id"].unique().tolist())


@app.get("/chats", tags=["chat"])
def chats(user: str = Depends(owner)):
    try:
        with connection() as con:
            return [dict(row) for row in con.execute(
                "SELECT id,title FROM chats WHERE owner=? ORDER BY created DESC,rowid DESC", (user,)
            )]
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not list private chat threads.")
        raise HTTPException(503, "Chat storage is unavailable. Check the writable state directory.") from exc


@app.post("/chats", status_code=201, tags=["chat"])
def new_chat(user: str = Depends(owner)):
    chat = uuid4().hex
    try:
        with connection() as con:
            con.execute("INSERT INTO chats(id,owner,title) VALUES(?,?,?)", (chat, user, "New conversation"))
            con.execute(
                "INSERT INTO chat_memory(chat,last_forecast) VALUES(?,?)",
                (chat, json.dumps({"forecasts": []})),
            )
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not create a private chat thread.")
        raise HTTPException(503, "Chat storage is unavailable. Check the writable state directory.") from exc
    return {"id": chat}


@app.get("/chats/{chat}", tags=["chat"])
def chat_history(chat: str, before: int | None = None, limit: int = Query(40, ge=1, le=100), user: str = Depends(owner)):
    try:
        with connection() as con:
            check(con, chat, user)
            return read_history(con, chat, limit, before)
    except HTTPException:
        raise
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not read private chat history.")
        raise HTTPException(503, "Chat storage is unavailable. Check the writable state directory.") from exc


@app.delete("/chats/{chat}", tags=["chat"])
def delete_chat(chat: str, user: str = Depends(owner)):
    try:
        with connection() as con:
            check(con, chat, user)
            con.execute("DELETE FROM chats WHERE id=?", (chat,))
    except HTTPException:
        raise
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not delete private chat thread.")
        raise HTTPException(503, "Chat storage is unavailable. Check the writable state directory.") from exc
    return {"deleted": True}


@app.post("/chats/{chat}/messages", tags=["chat"])
def ask(chat: str, prompt: Prompt, user: str = Depends(owner)):
    """Generate safely, save the exchange when possible, and never leak provider errors as HTTP 500."""
    try:
        with connection() as con:
            check(con, chat, user)
            history = read_history(con, chat, 12)
            past = history["messages"]
            last_id = history["last_id"]
            memory_row = con.execute(
                "SELECT last_forecast FROM chat_memory WHERE chat=?", (chat,)
            ).fetchone()
            if memory_row:
                try:
                    memory = json.loads(memory_row["last_forecast"])
                except (TypeError, ValueError):
                    memory = None
                if isinstance(memory, dict) and memory.get("forecasts"):
                    past.append({"role": "assistant", **memory})
            else:
                # Migrate legacy chats once: recover the newest saved forecast
                # so a short date-range follow-up still works after upgrade.
                memory = {"forecasts": []}
                for old_turn in con.execute(
                    "SELECT answer FROM turns WHERE chat=? ORDER BY id DESC", (chat,)
                ):
                    try:
                        old_reply = json.loads(old_turn["answer"])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(old_reply, dict) and old_reply.get("forecasts"):
                        memory = compact_forecast_memory(old_reply)
                        break
                con.execute(
                    "INSERT OR IGNORE INTO chat_memory(chat,last_forecast) VALUES(?,?)",
                    (chat, json.dumps(memory, ensure_ascii=False, allow_nan=False)),
                )
                if memory.get("forecasts"):
                    past.append({"role": "assistant", **memory})
    except HTTPException:
        raise
    except (sqlite3.Error, OSError) as exc:
        LOGGER.exception("Could not read chat history.")
        raise HTTPException(503, "Chat storage is unavailable. Check the writable state directory.") from exc

    question = prompt.question.strip()
    if not question:
        raise HTTPException(422, "Enter a question.")
    try:
        reply = agent_answer(question, past, prompt.context.model_dump())
        if not isinstance(reply, dict) or not isinstance(reply.get("content"), str):
            raise TypeError("The assistant returned an invalid reply shape.")
    except Exception:
        LOGGER.exception("Chat answer failed; returning a useful project fallback.")
        reply = {
            "content": (
                "I could not complete that answer from the project files just now. "
                "Try **What does this project do?**, **What did EDA find about stockouts?**, "
                "or **Which model had the lowest MAE in held-out evaluation?** Type `/help` for defaults."
            ),
            "sources": [], "forecasts": [], "assumptions": [],
            "mode": "Safe answer fallback",
        }

    try:
        serialized = json.dumps(reply, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        LOGGER.exception("Chat reply was not JSON serializable; storing a simple fallback.")
        reply = {
            "content": "I found project results but could not format the answer. Please retry or ask `/help`.",
            "sources": [], "forecasts": [], "assumptions": [],
            "mode": "Safe formatting fallback",
        }
        serialized = json.dumps(reply, ensure_ascii=False)

    try:
        with connection() as con:
            check(con, chat, user)
            con.execute("BEGIN IMMEDIATE")
            latest = con.execute("SELECT COALESCE(MAX(id),0) FROM turns WHERE chat=?", (chat,)).fetchone()[0]
            if latest != last_id:
                raise HTTPException(409, "Conversation changed. Refresh before sending again.")
            con.execute("INSERT INTO turns(chat,question,answer) VALUES(?,?,?)", (chat, question, serialized))
            if reply.get("forecasts"):
                memory = compact_forecast_memory(reply)
                con.execute(
                    "INSERT INTO chat_memory(chat,last_forecast,updated) VALUES(?,?,CURRENT_TIMESTAMP) "
                    "ON CONFLICT(chat) DO UPDATE SET last_forecast=excluded.last_forecast,updated=CURRENT_TIMESTAMP",
                    (chat, json.dumps(memory, ensure_ascii=False, allow_nan=False)),
                )
            if latest == 0:
                title = question[:68] or "New conversation"
                con.execute("UPDATE chats SET title=? WHERE id=?", (title, chat))
    except HTTPException:
        raise
    except (sqlite3.Error, OSError):
        LOGGER.exception("Could not save the completed chat turn.")
        reply["history_saved"] = False
    return reply


@app.post("/groq/check", tags=["chat"])
def groq_check():
    """Verify the configured Groq connection without exposing its key."""
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise HTTPException(503, "Set GROQ_API_KEY in the app's .env and restart FastAPI.")
    try:
        from langchain_groq import ChatGroq
        from . import config

        response = ChatGroq(model=config.MODEL, temperature=0, timeout=30, max_retries=0).invoke("Reply with OK.")
        return {"connected": bool(getattr(response, "content", "").strip())}
    except Exception as exc:
        LOGGER.exception("Groq connectivity check failed.")
        raise HTTPException(503, "The language model is unavailable. Check the server key, model name, and network connection.") from exc
