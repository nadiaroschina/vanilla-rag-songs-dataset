"""Тесты retrieval с фейковыми эмбеддингами (без загрузки модели)."""

import numpy as np
import pytest

from app.retriever import Retriever


class FakeRetriever(Retriever):
    """Retriever, который не грузит sentence-transformers — для unit-тестов."""

    def __init__(self, embeddings: np.ndarray, chunks: list[dict]):
        self.embeddings = embeddings
        self.chunks = chunks
        self.meta = {}
        self.model_name = "fake"
        self._model = None
        self._next_query_vec: np.ndarray | None = None

        # Те же инварианты, что и в реальном Retriever.__init__
        if self.embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"Число строк эмбеддингов ({self.embeddings.shape[0]}) "
                f"не совпадает с числом чанков ({len(self.chunks)})"
            )

    def encode_query(self, query: str) -> np.ndarray:
        if self._next_query_vec is None:
            raise RuntimeError("установите _next_query_vec перед search()")
        return self._next_query_vec


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / norms).astype(np.float32)


def _make_chunk(i: int) -> dict:
    return {
        "chunk_id": f"{i}_0",
        "doc_id": str(i),
        "artist": f"Artist {i}",
        "title": f"Song {i}",
        "album": "",
        "text": f"chunk {i}",
    }


def test_search_returns_at_most_k_results():
    embeddings = _normalize(np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32))
    chunks = [_make_chunk(i) for i in range(3)]
    r = FakeRetriever(embeddings, chunks)
    r._next_query_vec = np.array([1.0, 0.0], dtype=np.float32)

    hits = r.search("ignored", k=2)
    assert len(hits) == 2


def test_search_results_sorted_by_score_desc():
    embeddings = _normalize(
        np.array([[0, 1, 0], [1, 0, 0], [0.9, 0.1, 0]], dtype=np.float32)
    )
    chunks = [_make_chunk(i) for i in range(3)]
    r = FakeRetriever(embeddings, chunks)
    r._next_query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    hits = r.search("query", k=3)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0]["doc_id"] == "1"  # ровно [1, 0, 0]


def test_search_results_contain_required_fields():
    embeddings = _normalize(np.array([[1, 0], [0, 1]], dtype=np.float32))
    chunks = [_make_chunk(i) for i in range(2)]
    r = FakeRetriever(embeddings, chunks)
    r._next_query_vec = np.array([1.0, 0.0], dtype=np.float32)

    hits = r.search("query", k=2)
    required = {"text", "doc_id", "artist", "title", "score"}
    for hit in hits:
        assert required.issubset(hit.keys()), f"не хватает полей: {required - set(hit.keys())}"


def test_search_empty_query_returns_empty_list():
    embeddings = _normalize(np.array([[1, 0]], dtype=np.float32))
    r = FakeRetriever(embeddings, [_make_chunk(0)])
    assert r.search("", k=3) == []
    assert r.search("   ", k=3) == []


def test_size_mismatch_raises():
    embeddings = _normalize(np.array([[1, 0], [0, 1]], dtype=np.float32))
    chunks = [_make_chunk(0)]  # 2 эмбеддинга, 1 чанк — рассинхрон
    with pytest.raises(ValueError, match="не совпадает"):
        FakeRetriever(embeddings, chunks)
