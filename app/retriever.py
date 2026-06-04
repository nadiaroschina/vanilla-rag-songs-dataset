"""Retrieval: загрузка embeddings-индекса и top-k по cosine similarity."""

import json
from pathlib import Path

import numpy as np

from app.chunker import load_documents
from app.config import (
    EMBEDDING_MODEL,
    EMBEDDINGS_NPY,
    INDEX_CHUNKS_JSONL,
    INDEX_META_JSON,
    TOP_K,
)


class Retriever:
    def __init__(
        self,
        embeddings_path: Path = EMBEDDINGS_NPY,
        chunks_path: Path = INDEX_CHUNKS_JSONL,
        meta_path: Path = INDEX_META_JSON,
        model_name: str | None = None,
    ) -> None:
        self.embeddings = self._load_embeddings(embeddings_path)
        self.chunks = load_documents(chunks_path)
        self.meta = self._load_meta(meta_path)
        self.model_name = model_name or self.meta.get("model_name", EMBEDDING_MODEL)
        self._model = None  # ленивая загрузка — экономит время на тестах

        if self.embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"Число строк эмбеддингов ({self.embeddings.shape[0]}) "
                f"не совпадает с числом чанков ({len(self.chunks)})"
            )

    @staticmethod
    def _load_embeddings(path: Path) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(
                f"Индекс не найден: {path}. Запустите: uv run python scripts/build_index.py"
            )
        return np.load(path)

    @staticmethod
    def _load_meta(path: Path) -> dict:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return vec.astype(np.float32)

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        if not query.strip():
            return []

        k = min(k, len(self.chunks))
        query_vec = self.encode_query(query.strip())
        # Эмбеддинги нормализованы -> скалярное произведение = cosine similarity
        scores = self.embeddings @ query_vec

        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append(
                {
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "artist": chunk.get("artist", ""),
                    "title": chunk.get("title", ""),
                    "album": chunk.get("album", ""),
                    "score": float(scores[idx]),
                }
            )
        return results
