"""Smoke-проверка retriever: несколько запросов -> top-k со score."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retriever import Retriever

QUERIES = [
    "songs about heartbreak",
    "something about rain and loneliness",
    "road trip and freedom",
    "what is the capital of France?",
]


def main() -> None:
    r = Retriever()
    for q in QUERIES:
        print(f"\n=== {q!r} ===")
        hits = r.search(q, k=3)
        for i, h in enumerate(hits, 1):
            text_preview = h["text"][:80].replace("\n", " ")
            print(f"  [{i}] score={h['score']:.3f} · «{h['title']}» — {h['artist']}")
            print(f"      {text_preview}...")


if __name__ == "__main__":
    main()
