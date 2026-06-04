"""Ingestion: datasets.json -> documents.jsonl с метаданными."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DOCUMENTS_JSONL, RAW_DATASETS


def clean_text(text: str) -> str:
    """Минимальная очистка: тримминг и нормализация пробелов между абзацами."""
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def load_raw(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if "datasets" not in data:
        raise ValueError(f"В {path} нет ключа 'datasets'")
    return data["datasets"]


def to_documents(records: list[dict]) -> list[dict]:
    documents = []
    for record in records:
        text = clean_text(record.get("text", ""))
        if not text:
            continue
        documents.append(
            {
                "doc_id": record["id"],
                "artist": record.get("artist", ""),
                "title": record.get("title", ""),
                "album": record.get("album", ""),
                "source_file": "data/raw/datasets.json",
                "text": text,
            }
        )
    return documents


def write_documents(documents: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def run(input_path: Path = RAW_DATASETS, output_path: Path = DOCUMENTS_JSONL) -> int:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Не найден {input_path}. Запустите scripts/prepare_datasets.py."
        )
    records = load_raw(input_path)
    documents = to_documents(records)
    write_documents(documents, output_path)
    return len(documents)


def main() -> None:
    count = run()
    print(f"Записано {count} документов -> {DOCUMENTS_JSONL}")


if __name__ == "__main__":
    main()
