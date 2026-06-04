"""Build embeddings index: ingest + chunk + encode + save."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.chunker import load_documents, run as chunk_run
from app.config import (
    CHUNKS_JSONL,
    DATA_INDEX,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDINGS_NPY,
    INDEX_CHUNKS_JSONL,
    INDEX_META_JSON,
)
from ingest import run as ingest_run


def encode_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """Считает L2-нормализованные эмбеддинги для списка текстов."""
    from sentence_transformers import SentenceTransformer

    print(f"Загружаю модель: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"Кодирую {len(texts)} чанков...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def save_index(
    embeddings: np.ndarray,
    chunks_path: Path = CHUNKS_JSONL,
    model_name: str = EMBEDDING_MODEL,
) -> int:
    DATA_INDEX.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_NPY, embeddings)
    shutil.copy2(chunks_path, INDEX_CHUNKS_JSONL)

    meta = {
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "n_chunks": int(embeddings.shape[0]),
    }
    INDEX_META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return embeddings.shape[0]


def run() -> int:
    doc_count = ingest_run()
    chunk_count = chunk_run()
    chunks = load_documents(CHUNKS_JSONL)
    texts = [c["text"] for c in chunks]

    if not texts:
        raise ValueError("Нет чанков для индексации")

    embeddings = encode_texts(texts)

    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Размерность {embeddings.shape[1]} != ожидаемая {EMBEDDING_DIM} в config.py"
        )

    save_index(embeddings)
    print(
        f"Документов: {doc_count}, чанков: {chunk_count}, "
        f"матрица эмбеддингов: {embeddings.shape}"
    )
    return chunk_count


def main() -> None:
    run()
    print(f"Индекс сохранён -> {DATA_INDEX}")


if __name__ == "__main__":
    main()
