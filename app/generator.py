"""Demo-ответ: top-k фрагменты -> текст + источники (без внешней LLM)."""

from app.config import MIN_SCORE, TOP_K
from app.prompts import REFUSAL_EMPTY_QUESTION, REFUSAL_NO_CONTEXT
from app.retriever import Retriever


def build_answer(hits: list[dict]) -> str:
    """Формирует ответ только из чанков со score >= MIN_SCORE."""
    relevant = [h for h in hits if h["score"] >= MIN_SCORE]
    if not relevant:
        return REFUSAL_NO_CONTEXT

    parts = ["Нашлись песни, близкие по смыслу:"]
    for i, hit in enumerate(relevant, 1):
        header = f"\n[{i}] «{hit['title']}» — {hit['artist']}"
        if hit.get("album"):
            header += f" (альбом: {hit['album']})"
        header += f"  · score={hit['score']:.3f}"
        parts.append(header)
        parts.append(hit["text"])
    return "\n".join(parts)


def format_sources(hits: list[dict]) -> list[dict]:
    return [
        {
            "doc_id": hit["doc_id"],
            "artist": hit.get("artist", ""),
            "title": hit.get("title", ""),
            "album": hit.get("album", ""),
            "text": hit["text"],
            "score": hit["score"],
        }
        for hit in hits
    ]


def ask(
    question: str,
    k: int = TOP_K,
    retriever: Retriever | None = None,
) -> dict:
    """Вопрос -> ответ и список источников."""
    if not question.strip():
        return {"answer": REFUSAL_EMPTY_QUESTION, "sources": []}

    r = retriever or Retriever()
    hits = r.search(question.strip(), k=k)
    return {
        "answer": build_answer(hits),
        "sources": format_sources(hits),
    }
