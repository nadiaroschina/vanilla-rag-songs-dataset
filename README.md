# RAG Songs

Учебный RAG над текстами песен: **семантический поиск** по эмбеддингам, ответ с источниками.
Иногда помнишь о песне только что-то маленькое — какой-то вайб, обрывок строчки, общую тему. Названия не помнишь, имя исполнителя — тоже. Эта система ищет песни **по смыслу**, а не по точным словам.

**Документы разработки:** [doc/00_project_idea.md](doc/00_project_idea.md) · [doc/vision.md](doc/vision.md) · [doc/conventions.md](doc/conventions.md) · [doc/tasklist.md](doc/tasklist.md) · [doc/workflow.md](doc/workflow.md) · [doc/DATA.md](doc/DATA.md)

**Источник данных:** [sheacon/song_lyrics](https://huggingface.co/datasets/sheacon/song_lyrics) (Hugging Face) — открытый датасет с лирикой; альтернатива — [Song Lyrics Dataset (Kaggle, deepshah16)](https://www.kaggle.com/datasets/deepshah16/song-lyrics-dataset).

---

## Что отличает этот проект от reference-репозитория

Это реализация **домашнего задания** к репозиторию [MaratNotes/rag-tutorial](https://github.com/MaratNotes/rag-tutorial) с одним из улучшений из [IMPROVEMENTS.md](https://github.com/MaratNotes/rag-tutorial/blob/main/homework/IMPROVEMENTS.md):

> **Embeddings вместо TF-IDF** — поиск по смыслу, а не по совпадению слов.

| | Reference (TF-IDF) | Этот проект (embeddings) |
|--|--|--|
| Векторизация запроса | TF-IDF | `sentence-transformers/all-MiniLM-L6-v2` |
| Метрика | cosine на TF-IDF | cosine на dense-векторах (384-dim) |
| Запрос «songs about heartbreak» | мимо (нет точного слова «heartbreak» в большинстве песен) | находит «You're Gonna Hurt Yourself», «I Won't Cry Anymore» — синонимы и перефразировки |
| Запрос «something about rain and loneliness» | плохо (синонимы) | находит «Rain in Cups», «Softcore» — semantic match |
| Запрос «what is the capital of France?» | отказ (по словам редко совпадает) | отказ (top-score 0.31 < `MIN_SCORE=0.40`) |

Подробности — в [doc/vision.md](doc/vision.md#почему-embeddings-а-не-tf-idf).

---

## Требования

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (`brew install uv` или `pipx install uv`)

## Быстрый старт

```bash
# 1. Окружение
uv venv
uv sync

# 2. Подготовить данные (грузит ~8000 песен с Hugging Face, делает сэмпл ~1800)
uv run python scripts/prepare_datasets.py

# 3. Собрать индекс (ingest + chunk + encode эмбеддингами, ~30 сек)
uv run python scripts/build_index.py

# 4. Запуск UI
uv run streamlit run app/main.py
```

Откройте в браузере: <http://localhost:8501>

> **Замечание про данные:** `data/raw/datasets.json` уже зафиксирован в репозитории (1778 песен, выборка из [sheacon/song_lyrics](https://huggingface.co/datasets/sheacon/song_lyrics)). Шаг `prepare_datasets.py` нужен только если хочется собрать выборку заново (с другим `SAMPLE_SIZE`, `RANDOM_SEED` или из своего CSV).

---

## Demo-вопросы

В sidebar приложения или в поле ввода:

| Вопрос | Ожидание |
|--------|----------|
| `songs about heartbreak` | топ-3 со score > 0.5: песни про разбитое сердце |
| `something about rain and loneliness` | топ-3 со score ~0.55: «Rain in Cups», «Softcore» |
| `road trip and freedom` | топ-3 со score 0.43–0.5: песни про дорогу и свободу |
| `what is the capital of France?` | **отказ** (top-score < 0.40) |

### Скриншоты

**Semantic search в действии** — запрос `something about rain and loneliness` находит «Rain in Cups», «Softcore», «Sailing» (score 0.50–0.58). Это именно то, чего TF-IDF не умеет: ни одного точного совпадения по слову «loneliness», но смысл пойман.

![Semantic search: songs about rain and loneliness](doc/screenshots/02_songs_about_rain.jpg)

**Отказ на out-of-domain запрос** — `what is the capital of Italy?`: top-score 0.31 < `MIN_SCORE=0.40`, поэтому ответом становится фраза-отказ, а не выдуманная песня. Источники честно помечаются как нерелевантные.

![Refusal: out-of-domain question](doc/screenshots/01_capital_of_italy.jpg)

### Лог demo-проверки

Воспроизводится командой `uv run python scripts/check_generator.py`:

```
--- QUERY: 'songs about heartbreak' ---
  ✓ [1] score=0.567 · «Youre Gonna Hurt Yourself» — Frankie Valli
  ✓ [2] score=0.520 · «There You Sit Lonely» — The Turtles
  ✓ [3] score=0.516 · «I Wont Cry Anymore» — Marvin Gaye
  -> answered

--- QUERY: 'something about rain and loneliness' ---
  ✓ [1] score=0.580 · «Rain in Cups» — Animal Collective
  ✓ [2] score=0.559 · «Softcore» — Tamaryn
  ✓ [3] score=0.549 · «Rain in Cups» — Animal Collective
  -> answered

--- QUERY: 'road trip and freedom' ---
  ✓ [1] score=0.499 · «Dont Let Nobody Turn You Around» — Steve Miller Band
  ✓ [2] score=0.435 · «Its Only Life» — The Shins
  ✓ [3] score=0.433 · «Its Not the Miles Youve Traveled» — Loretta Lynn
  -> answered

--- QUERY: 'what is the capital of France?' ---
  ✗ [1] score=0.311 · «A fine romance» — Dave Brubeck
  ✗ [2] score=0.219 · «Goodbye Soleil» — Phoenix
  ✗ [3] score=0.209 · «Lebanese Blonde French Version» — Thievery Corporation
  -> REFUSED
```

`✓` — score ≥ `MIN_SCORE=0.40` (попадает в ответ).
`✗` — score < `MIN_SCORE` (фильтруется, ответ становится отказом).

---

## Проверка из консоли

```bash
# Все тесты
uv run pytest tests/ -v
# 18 тестов: chunking, retrieval, generator, end-to-end

# Smoke retrieval (топ-k для четырёх demo-запросов)
uv run python scripts/check_retrieval.py

# Smoke generator (полный ответ + источники)
uv run python scripts/check_generator.py
```

---

## Масштаб

| Метрика | Значение |
|---------|----------|
| Песен в `datasets.json` | **1778** |
| Чанков в индексе | **3838** |
| Размерность эмбеддингов | 384 (`all-MiniLM-L6-v2`) |
| Уникальных артистов | 256 |
| Тестов в pytest | **18** (6 chunking + 5 retrieval + 4 generator + 3 e2e) |

Цифры воспроизводятся: фиксированный `RANDOM_SEED=42` в `scripts/prepare_datasets.py`.

---

## Структура проекта

```
rag-songs/
├── app/
│   ├── config.py         # пути, TOP_K, MIN_SCORE, имя модели, параметры чанкинга
│   ├── chunker.py        # нарезка по куплетам
│   ├── retriever.py      # загрузка embeddings + cosine top-k
│   ├── generator.py      # сборка ответа из top-k + отказ
│   ├── prompts.py        # правила и тексты отказов
│   └── main.py           # Streamlit UI
├── scripts/
│   ├── prepare_datasets.py  # Kaggle/HF → data/raw/datasets.json
│   ├── ingest.py            # datasets.json → documents.jsonl
│   ├── build_index.py       # ingest + chunk + encode → embeddings.npy
│   ├── check_retrieval.py   # smoke top-k
│   └── check_generator.py   # smoke ответ + источники
├── data/
│   ├── raw/datasets.json    # коммитится — sample из HF
│   ├── processed/           # генерируется (documents.jsonl, chunks.jsonl)
│   └── index/               # генерируется (embeddings.npy, chunks.jsonl, meta.json)
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_generator.py
│   └── test_e2e.py
└── doc/
    ├── 00_project_idea.md
    ├── vision.md
    ├── conventions.md
    ├── tasklist.md
    ├── workflow.md
    └── DATA.md
```

---

## Пересборка индекса

После изменения `data/raw/datasets.json` (или параметров чанкинга в `app/config.py`):

```bash
uv run python scripts/build_index.py
```

---

## Ограничения MVP

- `all-MiniLM-L6-v2` — компромисс между качеством и скоростью на CPU; для русских запросов работает приличнее, чем TF-IDF, но не идеально (модель в основном английская).
- Demo-режим: ответ — это найденные фрагменты с пояснением, без внешней LLM поверх.
- Индексируется только лирика; метаданные (`artist`, `title`, `album`) — только для UI и источников.
- В индексе ~3800 чанков — numpy достаточно; для миллионов чанков понадобится векторная БД.

---

## Лицензия данных

Лирика принадлежит соответствующим правообладателям. Датасет `sheacon/song_lyrics` опубликован на Hugging Face; в этом репозитории зафиксирован сэмпл (~1800 песен) исключительно для воспроизводимости учебного pipeline. Подробности — в [doc/DATA.md](doc/DATA.md).
