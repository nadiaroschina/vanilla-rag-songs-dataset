"""Тесты generator: ответ из контекста, отказ, источники."""

from app.config import MIN_SCORE
from app.generator import build_answer, format_sources
from app.prompts import REFUSAL_NO_CONTEXT


def _hit(doc_id: str, score: float, title: str = "T", artist: str = "A") -> dict:
    return {
        "doc_id": doc_id,
        "artist": artist,
        "title": title,
        "album": "",
        "text": f"text for {doc_id}",
        "score": score,
    }


def test_build_answer_refuses_when_all_scores_below_min():
    hits = [_hit("1", MIN_SCORE - 0.01), _hit("2", 0.0)]
    assert build_answer(hits) == REFUSAL_NO_CONTEXT


def test_build_answer_includes_only_relevant():
    hits = [
        _hit("1", MIN_SCORE + 0.1, title="Relevant"),
        _hit("2", MIN_SCORE - 0.05, title="Below threshold"),
    ]
    answer = build_answer(hits)
    assert "Relevant" in answer
    assert "Below threshold" not in answer


def test_format_sources_preserves_all_hits_with_doc_id():
    hits = [_hit("a", 0.9), _hit("b", 0.1)]
    sources = format_sources(hits)
    assert len(sources) == 2
    for s in sources:
        assert "doc_id" in s
        assert "artist" in s
        assert "title" in s
        assert "score" in s


def test_format_sources_keeps_low_score_items():
    """Источники возвращаются все: пользователь сам видит, какие отрезаются по score."""
    hits = [_hit("1", 0.01)]
    sources = format_sources(hits)
    assert len(sources) == 1
