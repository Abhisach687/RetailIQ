"""Load and retrieve source-aware project, notebook, and metric evidence."""

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re

from src.backend.config import PROJECT

_OVERVIEW_NAME = "project_overview_and_findings.md"
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "about", "can", "did", "do", "does", "explain", "find", "i", "in", "is",
    "it", "me", "of", "on", "or", "our", "please", "say", "show", "tell",
    "the", "this", "to", "use", "we", "what", "when", "where", "which", "with",
    "you", "your",
}


def _source_path(relative):
    """Resolve corpus paths from the connected project, then packaged docs."""
    path = PROJECT / relative
    if path.is_file():
        return path
    packaged = Path(__file__).resolve().parents[2] / relative
    return packaged if packaged.is_file() else path


def _section_cards(source, text):
    """Split Markdown at headings and retain headings with each evidence passage."""
    cards = []
    heading = Path(source).stem.replace("_", " ").title()
    lines = []
    for line in text.splitlines():
        match = re.match(r"^#{1,4}\s+(.+?)\s*$", line)
        if match:
            body = "\n".join(lines).strip()
            if len(body) >= 35:
                cards.append({"source": f"{source}: {heading}", "text": body})
            heading = match.group(1).strip()
            lines = []
        else:
            lines.append(line)
    body = "\n".join(lines).strip()
    if len(body) >= 35:
        cards.append({"source": f"{source}: {heading}", "text": body})
    return cards


def _notebook_cards(path):
    """Extract notebook prose and bounded text outputs without indexing source code."""
    relative = path.relative_to(PROJECT).as_posix()
    try:
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    cards = []
    heading = path.stem
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        source = "".join(cell.get("source", [])).strip()
        if cell.get("cell_type") == "markdown" and source:
            headings = re.findall(r"^#{1,4}\s+(.+?)\s*$", source, re.M)
            if headings:
                heading = headings[-1].strip()
            body = re.sub(r"^#{1,4}\s+.+?$", "", source, flags=re.M).strip()
            if len(body) >= 35:
                cards.append({"source": f"{relative}: {heading}", "text": body[:5000]})
            continue
        if cell.get("cell_type") != "code":
            continue
        pieces = []
        for output in cell.get("outputs", []):
            value = output.get("text")
            if value:
                pieces.append("".join(value) if isinstance(value, list) else str(value))
            value = output.get("data", {}).get("text/plain")
            if value:
                pieces.append("".join(value) if isinstance(value, list) else str(value))
        body = "\n".join(piece.strip() for piece in pieces if piece.strip())
        body = re.sub(r"<[^>]+>", " ", body).strip()
        if len(body) >= 35:
            cards.append({
                "source": f"{relative}: {heading} (cell {number} output)",
                "text": body[:3500],
            })
    return cards


def _metric_cards():
    """Expose current saved comparison rows as searchable, source-aware facts."""
    path = PROJECT / "metrics/model_comparison/model_comparison.csv"
    if not path.is_file():
        return []
    try:
        import pandas as pd
        frame = pd.read_csv(path)
    except (OSError, ValueError, ImportError):
        return []
    cards = []
    for row in frame.to_dict(orient="records"):
        model = str(row.get("label", row.get("model", "model")))
        split = str(row.get("split", "evaluation"))
        values = [
            f"{key}={value:.6g}"
            for key, value in row.items()
            if key not in {"model", "label", "split"}
            and isinstance(value, (int, float))
        ]
        cards.append({
            "source": f"metrics/model_comparison/model_comparison.csv: {model}, {split}",
            "text": f"{model} ({split}): " + ", ".join(values),
        })
    return cards


def _corpus_signature():
    paths = []
    overview = _source_path(_OVERVIEW_NAME)
    if overview.is_file():
        paths.append(overview)
    notebook_dir = PROJECT / "notebooks"
    if notebook_dir.is_dir():
        paths.extend(sorted(notebook_dir.glob("*.ipynb")))
    metric_dir = PROJECT / "metrics"
    if metric_dir.is_dir():
        paths.extend(sorted(metric_dir.glob("*.md")))
        paths.extend(sorted(metric_dir.glob("*/metrics.md")))
    comparison = PROJECT / "metrics/model_comparison/model_comparison.csv"
    if comparison.is_file():
        paths.append(comparison)
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths if path.is_file())


@lru_cache(maxsize=2)
def _load_documents(signature):
    """Load canonical prose, notebook findings, and current metric references."""
    del signature
    cards = []
    overview = _source_path(_OVERVIEW_NAME)
    if overview.is_file():
        try:
            cards.extend(_section_cards(_OVERVIEW_NAME, overview.read_text(encoding="utf-8-sig")))
        except (OSError, UnicodeError):
            pass
    notebook_dir = PROJECT / "notebooks"
    if notebook_dir.is_dir():
        for notebook in sorted(notebook_dir.glob("*.ipynb")):
            cards.extend(_notebook_cards(notebook))
    metric_dir = PROJECT / "metrics"
    if metric_dir.is_dir():
        markdown_files = [metric_dir / "metrics_guide.md", *sorted(metric_dir.glob("*/metrics.md"))]
        for path in markdown_files:
            if not path.is_file():
                continue
            try:
                relative = path.relative_to(PROJECT).as_posix()
                cards.extend(_section_cards(relative, path.read_text(encoding="utf-8-sig")))
            except (OSError, UnicodeError):
                continue
    cards.extend(_metric_cards())
    unique = {}
    for card in cards:
        unique[(card["source"], card["text"])] = card
    return list(unique.values())


def documents():
    """Return evidence from all maintained local project sources."""
    return _load_documents(_corpus_signature())


def _tokens(text):
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        if token in _STOP_WORDS or len(token) <= 1:
            continue
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
            token = token[:-1]
        tokens.append(token)
    return tokens


def _lexical_search(question, cards, limit=24):
    """BM25-style retrieval over tokenized source text, with no network dependency."""
    query = _tokens(question)
    if not query or not cards:
        return []
    docs = [_tokens(card["source"] + " " + card["text"]) for card in cards]
    lengths = [len(doc) for doc in docs]
    average = sum(lengths) / max(1, len(lengths))
    term_counts = [Counter(doc) for doc in docs]
    document_frequency = Counter(token for counts in term_counts for token in counts)
    k1, b = 1.5, 0.75
    ranked = []
    for index, counts in enumerate(term_counts):
        score = 0.0
        for term in query:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = math.log(1 + (len(docs) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequency + k1 * (1 - b + b * lengths[index] / max(1, average))
            score += idf * frequency * (k1 + 1) / denominator
        if score > 0:
            ranked.append((score, index))
    ranked.sort(reverse=True)
    return [dict(cards[index], relevance=float(score)) for score, index in ranked[:limit]]


def search_documents(question, model=None, limit=8):
    """Fuse BM25 and local semantic retrieval, retaining citation metadata."""
    cards = documents()
    if model:
        cards = [
            card for card in cards
            if not (
                card["source"].startswith("metrics/")
                and not card["source"].startswith("metrics/metrics_guide.md")
                and not card["source"].startswith("metrics/model_comparison/")
                and not card["source"].startswith(f"metrics/{model}/")
            )
        ]
    lexical = _lexical_search(question, cards, limit=max(24, limit * 3))
    semantic = []
    try:
        from .rag import search as semantic_search
        semantic = semantic_search(question, cards, model=model, limit=max(24, limit * 3))
    except Exception:
        semantic = []
    fused = {}
    for rank, card in enumerate(lexical, start=1):
        key = (card["source"], card["text"])
        fused.setdefault(key, {"card": card, "score": 0.0})["score"] += 1 / (60 + rank)
    for rank, card in enumerate(semantic, start=1):
        key = (card["source"], card["text"])
        entry = fused.setdefault(key, {"card": card, "score": 0.0})
        entry["score"] += 1 / (60 + rank)
        entry["card"] = card
    ranked = sorted(fused.values(), key=lambda entry: entry["score"], reverse=True)
    overview = [
        entry for entry in ranked
        if str(entry["card"].get("source", "")).startswith(_OVERVIEW_NAME)
    ]
    # Keep canonical project context in front; notebooks add detail after it.
    ordered = overview[:1] + [entry for entry in ranked if entry not in overview[:1]]
    return [dict(entry["card"], relevance=float(entry["score"])) for entry in ordered[:limit]]


def has_relevant_evidence(question, cards):
    """Reject unrelated semantic matches while allowing short project questions."""
    if not cards:
        return False
    query = set(_tokens(question))
    if not query:
        return False
    required = 1 if len(query) == 1 else 2 if len(query) == 2 else max(2, math.ceil(len(query) * 0.35))
    return any(
        len(query & set(_tokens(card.get("source", "") + " " + card.get("text", "")))) >= required
        for card in cards
    )
