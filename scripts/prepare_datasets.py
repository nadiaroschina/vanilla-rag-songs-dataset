"""Подготовка datasets.json из исходных данных.

Поддерживает два источника:

1. **Kaggle CSV** — `data/raw/song_lyrics.csv` или папка `data/raw/csv/`
   с CSV-файлами вида `Artist.csv` (формат датасета deepshah16).
   Скачать: https://www.kaggle.com/datasets/deepshah16/song-lyrics-dataset

2. **Hugging Face fallback** — открытый датасет, грузится через
   `datasets.load_dataset(...)`. Используется, если Kaggle CSV отсутствует.

Скрипт выбирает то, что нашлось, делает stratified-выборку по артистам и
пишет `data/raw/datasets.json` в формате:

    { "datasets": [ { "id", "artist", "title", "album", "text" }, ... ] }
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DATA_RAW, RAW_DATASETS

SAMPLE_SIZE = 2000
RANDOM_SEED = 42
MIN_LYRIC_CHARS = 200       # отсекаем слишком короткие/пустые лирики
MAX_LYRIC_CHARS = 4000      # отсекаем слишком длинные (обрезаем)
PER_ARTIST_CAP = 8          # не больше N песен с одного артиста — для разнообразия


def normalize_lyric(raw: str) -> str:
    """Нормализация переносов строк, обрезка пробелов.

    Лирика в исходниках бывает с `/` вместо переносов (HuggingFace) — конвертируем.
    """
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Некоторые источники хранят строки через ` / `; восстанавливаем переносы.
    if "\n" not in text and " / " in text:
        text = text.replace(" / ", "\n")
    text = text.strip()
    # схлопываем 3+ переноса в 2 (граница куплета)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    if len(text) > MAX_LYRIC_CHARS:
        text = text[:MAX_LYRIC_CHARS].rsplit("\n\n", 1)[0]
    return text


# --- Источник 1: Kaggle CSV (deepshah16) ---------------------------------

def find_kaggle_csvs() -> list[Path]:
    """Ищет CSV в data/raw/: либо общий файл, либо папку csv/."""
    paths: list[Path] = []
    single = DATA_RAW / "song_lyrics.csv"
    if single.exists():
        paths.append(single)
    csv_dir = DATA_RAW / "csv"
    if csv_dir.is_dir():
        paths.extend(sorted(csv_dir.glob("*.csv")))
    return paths


def read_kaggle_csv(path: Path) -> list[dict]:
    records: list[dict] = []
    # имя файла может содержать имя артиста, если в CSV колонки нет
    artist_from_filename = path.stem
    with path.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            artist = (row.get("Artist") or row.get("artist") or artist_from_filename).strip()
            title = (row.get("Title") or row.get("title") or row.get("Song") or "").strip()
            album = (row.get("Album") or row.get("album") or "").strip()
            lyric = row.get("Lyric") or row.get("lyric") or row.get("Lyrics") or ""
            lyric = normalize_lyric(lyric)
            if not title or len(lyric) < MIN_LYRIC_CHARS:
                continue
            records.append(
                {"artist": artist, "title": title, "album": album, "text": lyric}
            )
    return records


def load_from_kaggle() -> list[dict] | None:
    paths = find_kaggle_csvs()
    if not paths:
        return None
    print(f"Источник: Kaggle CSV ({len(paths)} файлов)")
    all_records: list[dict] = []
    for p in paths:
        try:
            all_records.extend(read_kaggle_csv(p))
        except Exception as e:
            print(f"  пропускаю {p.name}: {e}")
    return all_records or None


# --- Источник 2: Hugging Face fallback ------------------------------------

HF_CANDIDATES = [
    # (dataset_id, split, field map: artist/title/lyric, опциональный album)
    (
        "sheacon/song_lyrics",
        "train",
        {"artist": "artist", "title": "title", "lyric": "lyrics", "album": None},
    ),
]

HF_STREAM_LIMIT = SAMPLE_SIZE * 6  # читаем с запасом для фильтра и stratified-выборки


def load_from_huggingface() -> list[dict] | None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("Hugging Face fallback недоступен: установите `datasets` (uv add datasets).")
        return None

    for ds_id, split, fmap in HF_CANDIDATES:
        try:
            print(f"Пробую Hugging Face: {ds_id} [{split}] (streaming)")
            # streaming чтобы не качать весь датасет — нам нужно ~12000 кандидатов
            ds = load_dataset(ds_id, split=split, streaming=True)
        except Exception as e:
            print(f"  не вышло: {e}")
            continue

        records: list[dict] = []
        for row in ds:
            lyric = normalize_lyric(str(row.get(fmap["lyric"], "")))
            title = str(row.get(fmap["title"], "")).strip()
            artist = str(row.get(fmap["artist"], "")).strip() or "Unknown"
            album = ""
            if fmap.get("album") and row.get(fmap["album"]):
                album = str(row[fmap["album"]]).strip()
            if not title or len(lyric) < MIN_LYRIC_CHARS:
                continue
            records.append(
                {"artist": artist, "title": title, "album": album, "text": lyric}
            )
            if len(records) >= HF_STREAM_LIMIT:
                break
        if records:
            print(f"  загружено {len(records)} песен из {ds_id}")
            return records
    return None


# --- Sampling + write -----------------------------------------------------

def stratified_sample(records: list[dict], target: int, per_artist_cap: int) -> list[dict]:
    """Сэмпл с ограничением на число песен от одного артиста."""
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(records)

    by_artist: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_artist[r["artist"]].append(r)

    capped: list[dict] = []
    for artist, songs in by_artist.items():
        capped.extend(songs[:per_artist_cap])

    rng.shuffle(capped)
    return capped[:target]


def assign_ids(records: list[dict]) -> list[dict]:
    return [{"id": str(i), **r} for i, r in enumerate(records)]


def write_datasets_json(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"datasets": records}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    records = load_from_kaggle()
    if not records:
        records = load_from_huggingface()
    if not records:
        print(
            "Источник данных не найден. Скачайте Kaggle dataset:\n"
            "  https://www.kaggle.com/datasets/deepshah16/song-lyrics-dataset\n"
            "и положите CSV в data/raw/song_lyrics.csv (или папку data/raw/csv/).",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Всего записей до фильтра: {len(records)}")
    sampled = stratified_sample(records, target=SAMPLE_SIZE, per_artist_cap=PER_ARTIST_CAP)
    with_ids = assign_ids(sampled)
    write_datasets_json(with_ids, RAW_DATASETS)
    print(f"Записано {len(with_ids)} песен -> {RAW_DATASETS}")


if __name__ == "__main__":
    main()
