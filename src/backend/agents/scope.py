"""Small deterministic handlers for greetings, help, and out-of-scope requests."""

import re
from pathlib import Path

from ..config import PROJECT

HELP_TEXT = """## What RetailIQ chat can answer

Ask about the project's purpose, the FreshRetailNet-LT dataset, findings from
Initial Data Assessment and EDA, feature engineering, saved model metrics,
actual-versus-predicted results, or predictions for dates covered by the selected
model and evaluation period. The chat uses the sidebar model and split unless
you name another scope in the question. A selected series from Forecast explorer
is applied to forecast and series-score questions.

### Try these questions

- What does this project do?
- Tell me about the dataset and what `sale_amount` means.
- What did we find in Initial Data Assessment about missing dates?
- What did EDA find about stockouts?
- Which model had the lowest MAE in held-out evaluation?
- What was the selected model's MAE for the selected series?
- Compare actual and predicted sales for the selected model from 2025-06-30 to 2025-07-07.
- What was predicted on July 5, 2025?
- What prediction dates are available for this selected model and period?
- Can you predict July 2026 for the selected product?

### Defaults and unavailable dates

- Model and evaluation period come from the sidebar. A named model or split in a
  question overrides that selection; a model comparison reads every saved model.
- MAE is the default score metric. A selected series is used when available;
  otherwise scorecards use their shared evaluation rows and forecasts aggregate
  the matching rows. Aggregate values are normalized sales, not revenue or units.
- Date ranges are inclusive. If dates are omitted, forecast questions use the
  full saved date range for the selected period.
- When saved predictions do not cover the requested dates, the answer says so,
  gives the available range, and displays the saved predictions it can provide.
  A fresh forecast requires one selected city-store-product series and a model
  checkpoint that is ready in the API environment. It never extends a model's
  configured forecast horizon.
- Missing actuals remain blank, not zero. Stockout patterns do not prove lost
  demand or causation.
"""

_GREETING = re.compile(
    r"^\s*(?:hi|hello|hey|howdy|greetings|good\s+(?:morning|afternoon|evening))"
    r"(?:[\s,]+(?:there|retailiq|assistant))?"
    r"(?:[\s,]+(?:how are you(?: doing)?|how is it going|what's up))?[\s,!.?]*$",
    re.IGNORECASE,
)
_HELP = re.compile(
    r"^\s*/?help(?:\s+me)?(?:\s+please)?\s*[?!.]*$|"
    r"\b(?:what can (?:i|we|you|it|retailiq|the chatbot|the assistant) (?:ask|answer|do|help with)|"
    r"what can you help me with|what questions can (?:i|we|you) ask|"
    r"what can you answer|what are your capabilities|how should i ask|"
    r"how can you help|show (?:me )?(?:some )?(?:examples|questions)|"
    r"what should i ask)\b",
    re.IGNORECASE,
)


def is_greeting(question):
    return bool(_GREETING.fullmatch(question.strip()))


def is_help_command(question):
    return bool(_HELP.search(question.strip()))


def greeting_reply():
    return {
        "content": (
            "Hello! I can answer questions about RetailIQ's data, notebook findings, "
            "saved model results, and predictions. What would you like to know?\n\n"
            "Try: **What does this project do?** or **Which model had the lowest MAE "
            "in held-out evaluation?** Type `/help` for examples and defaults."
        ),
        "sources": [],
        "forecasts": [],
        "assumptions": [],
        "mode": "RetailIQ greeting",
    }


def help_reply():
    path = PROJECT / "chatbot_guide_for_the_user.md"
    if path.is_file():
        try:
            content = path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            content = HELP_TEXT
    else:
        content = HELP_TEXT
    return {"content": content, "sources": [], "forecasts": [], "assumptions": [], "mode": "RetailIQ help"}


def out_of_scope_reply(question=""):
    """Refuse without guessing and point the user to a working project question."""
    suggestion = "What did EDA find about stockouts?"
    if re.search(r"\b(?:weather|precipitation|rain|temperature)\b", question, re.I):
        suggestion = "What relationship did the EDA find between weather and sales?"
    elif re.search(r"\b(?:model|forecast|sales?|score|mae)\b", question, re.I):
        suggestion = "Which model had the lowest MAE in held-out evaluation?"
    elif re.search(r"\b(?:dataset|data|columns?|features?)\b", question, re.I):
        suggestion = "What does `sale_amount` mean in this dataset?"
    return {
        "content": (
            "I cannot answer that from project context, but please ask something "
            f"I can check, such as: **{suggestion}**\n\n"
            "I can also answer about project findings, model scores, saved "
            "actual-versus-predicted data, and forecast date availability. Type `/help` for examples."
        ),
        "sources": [],
        "forecasts": [],
        "assumptions": [],
        "mode": "Outside project scope",
    }
