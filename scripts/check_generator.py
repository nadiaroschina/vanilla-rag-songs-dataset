"""Smoke-проверка generator: ответ + источники по нескольким запросам."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.generator import ask

QUERIES = [
    "songs about heartbreak",
    "something about rain and loneliness",
    "what is the capital of France?",  # negative
]


def main() -> None:
    for q in QUERIES:
        print(f"\n{'=' * 60}\nЗАПРОС: {q!r}\n{'=' * 60}")
        result = ask(q, k=3)
        print(result["answer"])
        print(f"\nИсточников: {len(result['sources'])}")
        for s in result["sources"]:
            print(f"  - doc_id={s['doc_id']} · «{s['title']}» — {s['artist']} · score={s['score']:.3f}")


if __name__ == "__main__":
    main()
