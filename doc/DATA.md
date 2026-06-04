# Данные и назначение репозитория

Документ описывает, **какие данные** использует RAG, **откуда** они взяты и **что именно** попадает в индекс.

---

## Назначение репозитория

**Для кого:** студенты курса по RAG; те, кто хочет увидеть в работе семантический поиск (embeddings) против lexical (TF-IDF).

**Что демонстрирует:**

- полный offline-pipeline: сырые данные → документы → чанки → embeddings → поиск → demo-ответ;
- ответ **только по найденным фрагментам** с указанием источника (исполнитель, название песни, `doc_id`, score);
- явный **отказ**, если релевантного контекста нет (max score < `MIN_SCORE`);
- Streamlit UI для интерактивной проверки.

**Границы MVP:**

- семантический поиск через `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU-friendly);
- demo-режим без внешних LLM-API;
- локальный корпус — подмножество из открытого датасета (~2000 песен);
- не production-система, а **учебный шаблон**.

**Главное отличие от reference-проекта** (`rag-tutorial`): здесь embeddings, а не TF-IDF. Это реализация одного из улучшений, перечисленных в `IMPROVEMENTS.md` reference-репозитория.

---

## Источник данных

| Источник | Файл в проекте | Комментарий |
|----------|----------------|-------------|
| [Song Lyrics Dataset (Kaggle, deepshah16)](https://www.kaggle.com/datasets/deepshah16/song-lyrics-dataset) | `data/raw/song_lyrics.csv` (или папка `csv/`) | Скачивается локально (Kaggle). **Не коммитится** — см. `.gitignore`. |
| Подготовленный корпус | `data/raw/datasets.json` | ~2000 песен: `id`, `artist`, `title`, `album`, `text`. **Коммитится** — готовый demo-набор. |
| Скрипт подготовки | `scripts/prepare_datasets.py` | Парсит сырой CSV, фильтрует пустые лирики, делает stratified-выборку по артистам, пишет `datasets.json`. |

**Лицензия:** `Song Lyrics Dataset` на Kaggle опубликован под пользовательской лицензией датасета — см. страницу Kaggle. Лирика принадлежит соответствующим правообладателям; используется только в учебных целях, без перепродажи и без массовой публикации полного корпуса. В нашем репозитории мы коммитим подмножество исключительно для воспроизводимости учебного pipeline.

**Дата выгрузки:** подготовлено для домашнего задания, **2026**.

---

## Что индексируем

| Поле / артефакт | Индексируется? | Где используется |
|-----------------|:--------------:|------------------|
| `text` (поле `Lyric`) | **Да** | embeddings.npy, поиск, demo-ответ |
| `artist` | Нет (метаданные) | UI, источники |
| `title` | Нет (метаданные) | UI, источники |
| `album` | Нет (метаданные) | UI, источники |
| `doc_id` | Нет (метаданные) | UI, источники — стабильный идентификатор |

**Pipeline:**

```
datasets.json → documents.jsonl → chunks.jsonl → embeddings.npy + chunks.jsonl + meta.json
```

- **Чанки:** нарезка по куплетам (split на `\n\n`), `max_chars=600`, `overlap=80` (`app/chunker.py`).
- **Embeddings:** `all-MiniLM-L6-v2`, нормализованные L2, скалярное произведение = cosine similarity (`scripts/build_index.py`).
- **Поиск:** `np.dot(query_emb, matrix.T)`, top-k индексов (`app/retriever.py`).

---

## Что не индексируем

| Не индексируется | Причина |
|------------------|---------|
| `data/raw/song_lyrics.csv` | сырой CSV — только для локальной подготовки `datasets.json` |
| `Link` из исходного CSV | не нужен для retrieval; источник восстанавливается по `artist + title` |
| Метаданные (`artist`, `title`, `album`) | в векторах не участвуют — это поля для UI/sources, не для поиска |
| Секреты, API-ключи | demo-режим без внешних LLM |
| `data/processed/*.jsonl` | промежуточные артефакты, генерируются скриптами |
| `data/index/*` | индекс пересобирается командой `build_index.py` |

---

## Состав demo-корпуса

После запуска `scripts/prepare_datasets.py` в `data/raw/datasets.json` будет ~2000 песен. Выборка — stratified по артистам, чтобы в индексе была разнообразная подборка стилей и тем.

**Demo-запросы в UI:**

| Запрос | Ожидание |
|--------|----------|
| `songs about heartbreak` | релевантные песни в топе со score > `MIN_SCORE` |
| `something about rain and loneliness` | semantic match (TF-IDF здесь обычно не работает) |
| `road trip and freedom` | songs про дорогу, побег, машины |
| `what is the capital of France?` | **отказ** (не из домена) |

---

## Как обновить данные

1. Скачать `song_lyrics.csv` (или папку `csv/`) с Kaggle: <https://www.kaggle.com/datasets/deepshah16/song-lyrics-dataset> → положить в `data/raw/`.
2. (Опционально) поправить `SAMPLE_SIZE` в `scripts/prepare_datasets.py`.
3. Запустить: `uv run python scripts/prepare_datasets.py`
4. Пересобрать индекс: `uv run python scripts/build_index.py`

---

## Связанные документы

- [00_project_idea.md](00_project_idea.md) — идея, мотивация, целевая аудитория
- [vision.md](vision.md) — стек, границы MVP, почему embeddings
- [tasklist.md](tasklist.md) — итерационный план
