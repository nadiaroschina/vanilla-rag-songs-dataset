"""End-to-end (custom): ingest -> chunk -> chunks готовы к энкодингу.

Этот тест требует только chunker/ingest — без загрузки модели sentence-transformers.
Проверяет, что pipeline можно пройти от сырого datasets.json до chunks.jsonl
на минимальном sample, и что метаданные корректно протаскиваются через все этапы.
"""

import json

from app.chunker import chunk_document, load_documents
from app.config import RAW_DATASETS
from scripts.ingest import to_documents


SAMPLE = {
    "datasets": [
        {
            "id": "100",
            "artist": "Sample Artist",
            "title": "Rainy Day",
            "album": "Demo Album",
            "text": "Drops on the window pane.\n\nI miss you in the rain.",
        },
        {
            "id": "101",
            "artist": "Other",
            "title": "Road Song",
            "album": "",
            "text": "Highway calling, engine running.\n\nLet's just drive away.",
        },
    ]
}


def test_full_pipeline_to_chunks(tmp_path):
    # 1. Ingest sample -> documents
    docs = to_documents(SAMPLE["datasets"])
    assert len(docs) == 2
    assert docs[0]["doc_id"] == "100"
    assert docs[0]["artist"] == "Sample Artist"

    # 2. Chunk every document
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))

    assert len(all_chunks) >= 2  # минимум один чанк на песню
    doc_ids = {c["doc_id"] for c in all_chunks}
    assert doc_ids == {"100", "101"}

    # 3. Метаданные сохраняются
    for chunk in all_chunks:
        assert chunk["artist"] in {"Sample Artist", "Other"}
        assert chunk["text"]
        assert chunk["chunk_id"].startswith(chunk["doc_id"] + "_")


def test_ingest_skips_empty_text():
    """Кастомная проверка: песни с пустой лирикой не попадают в документы."""
    records = [
        {"id": "1", "artist": "A", "title": "T", "album": "", "text": ""},
        {"id": "2", "artist": "B", "title": "T2", "album": "", "text": "   "},
        {"id": "3", "artist": "C", "title": "T3", "album": "", "text": "real lyric"},
    ]
    docs = to_documents(records)
    assert len(docs) == 1
    assert docs[0]["doc_id"] == "3"


def test_raw_datasets_path_consistent():
    """Конфиг и pipeline указывают на один и тот же raw-файл."""
    assert RAW_DATASETS.name == "datasets.json"
    assert RAW_DATASETS.parent.name == "raw"
