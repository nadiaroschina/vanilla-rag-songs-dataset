"""Конфигурация: пути, параметры чанкинга, top_k, модель эмбеддингов."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_INDEX = ROOT / "data" / "index"

RAW_DATASETS = DATA_RAW / "datasets.json"
DOCUMENTS_JSONL = DATA_PROCESSED / "documents.jsonl"
CHUNKS_JSONL = DATA_PROCESSED / "chunks.jsonl"

EMBEDDINGS_NPY = DATA_INDEX / "embeddings.npy"
INDEX_CHUNKS_JSONL = DATA_INDEX / "chunks.jsonl"
INDEX_META_JSON = DATA_INDEX / "meta.json"

# Параметры retrieval
TOP_K = 5
MIN_SCORE = 0.40

# Параметры чанкинга (тексты песен короткие — куплеты обычно укладываются в 1 чанк)
CHUNK_MAX_CHARS = 600
CHUNK_OVERLAP = 80

# Модель эмбеддингов
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
