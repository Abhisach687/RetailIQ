"""Persistent hybrid retrieval over the project overview, notebooks, and metrics."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
from threading import RLock

os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import PROJECT

EMBEDDING_MODEL = os.getenv("RETAILIQ_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
INDEX_DIR = Path(os.getenv("RETAILIQ_RAG_DIR", str(PROJECT / "state" / "rag" / "chroma")))
COLLECTION = "retailiq_" + hashlib.sha256(EMBEDDING_MODEL.encode()).hexdigest()[:12]
_LOCK = RLock()


def _allowed(source, model):
    """Prevent one model's metric notes from leaking into another model answer."""
    return not (
        model and source.startswith("metrics/")
        and not source.startswith("metrics/metrics_guide.md")
        and not source.startswith(f"metrics/{model}/")
        and not source.startswith("metrics/model_comparison/")
    )


@lru_cache(maxsize=2)
def _store(model_name, directory):
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": os.getenv("RETAILIQ_EMBEDDING_DEVICE", "cpu")},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        show_progress=False,
    )
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=directory,
        collection_metadata={"hnsw:space": "cosine"},
    )


def _chunk(cards):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("RETAILIQ_RAG_CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("RETAILIQ_RAG_CHUNK_OVERLAP", "140")),
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    docs, ids = [], []
    for card in cards:
        source = str(card.get("source", "project evidence"))
        for number, doc in enumerate(splitter.create_documents([str(card.get("text", ""))])):
            body = doc.page_content.strip()
            if len(body) < 35:
                continue
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            doc_id = hashlib.sha256(f"{source}\0{number}\0{digest}".encode("utf-8")).hexdigest()
            doc.page_content = body
            doc.metadata.update({"source": source, "doc_id": doc_id, "content_hash": digest})
            docs.append(doc)
            ids.append(doc_id)
    return docs, ids


def _index(cards):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    docs, ids = _chunk(cards)
    store = _store(EMBEDDING_MODEL, str(INDEX_DIR.resolve()))
    current = store.get(include=["metadatas"])
    existing_ids = current.get("ids", [])
    metadata = dict(zip(existing_ids, current.get("metadatas", [])))
    desired = set(ids)
    stale = [doc_id for doc_id in existing_ids if doc_id not in desired]
    if stale:
        store.delete(ids=stale)
    changed_docs, changed_ids = [], []
    for doc, doc_id in zip(docs, ids):
        previous = metadata.get(doc_id) or {}
        if previous.get("content_hash") != doc.metadata["content_hash"]:
            changed_docs.append(doc)
            changed_ids.append(doc_id)
    batch_size = 64
    for start in range(0, len(changed_docs), batch_size):
        store.add_documents(changed_docs[start : start + batch_size], ids=changed_ids[start : start + batch_size])
    return store


def _tokens(value):
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _diverse(candidates, limit):
    """Greedy MMR-style reranking balances relevance and passage diversity."""
    chosen, remaining = [], list(candidates)
    while remaining and len(chosen) < limit:
        best_index, best_score = 0, float("-inf")
        for index, item in enumerate(remaining):
            tokens = _tokens(item["text"])
            redundancy = max((
                len(tokens & other["_tokens"]) / max(1, len(tokens | other["_tokens"]))
                for other in chosen
            ), default=0.0)
            score = item["relevance"] - 0.24 * redundancy
            if score > best_score:
                best_index, best_score = index, score
        selected = remaining.pop(best_index)
        selected["_tokens"] = _tokens(selected["text"])
        chosen.append(selected)
    for item in chosen:
        item.pop("_tokens", None)
    return chosen


def search(question, cards, model=None, limit=8):
    """Return dense passages; the caller fuses them with local BM25 retrieval."""
    if os.getenv("RETAILIQ_RAG_DISABLE", "").casefold() in {"1", "true", "yes"}:
        return []
    with _LOCK:
        store = _index(cards)
        minimum = float(os.getenv("RETAILIQ_RAG_MIN_RELEVANCE", "0.12"))
        matches = store.similarity_search_with_relevance_scores(question, k=min(40, max(12, limit * 4)))
        candidates, seen = [], set()
        for document, score in matches:
            source = str(document.metadata.get("source", ""))
            doc_id = document.metadata.get("doc_id")
            if score < minimum or not doc_id or doc_id in seen or not _allowed(source, model):
                continue
            candidates.append({
                "source": source,
                "text": document.page_content,
                "relevance": float(score),
                "doc_id": doc_id,
            })
            seen.add(doc_id)
        candidates.sort(key=lambda item: item["relevance"], reverse=True)
        return _diverse(candidates, limit)
