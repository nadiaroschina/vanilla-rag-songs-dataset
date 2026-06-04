# Tasklist — итерационный план разработки

Опирается на: [vision.md](vision.md) · [conventions.md](conventions.md) · [00_project_idea.md](00_project_idea.md) · [workflow.md](workflow.md)

**Правило:** одна итерация = один проверяемый результат. Не переходить дальше, пока текущий шаг не протестирован.

---

## Отчёт по прогрессу

| Итерация | Название | Статус | Проверка |
|:--------:|----------|:------:|----------|
| 0 | Каркас проекта | ✅ | `uv sync` без ошибок |
| 1 | Данные с Kaggle | ✅ | `datasets.json` читается, ≥1000 записей |
| 2 | Ingestion | ✅ | `documents.jsonl` создан |
| 3 | Chunking | ✅ | `chunks.jsonl` + тест chunking |
| 4 | Индекс (embeddings) | ✅ | `embeddings.npy` + `chunks.jsonl` в `data/index/` |
| 5 | Retrieval | ✅ | top-k + score в консоли |
| 6 | Demo-ответ | ✅ | ответ + источники без UI |
| 7 | Streamlit UI | ✅ | 3 demo-вопроса + отказ в браузере |
| 8 | Тесты и README | ✅ | `pytest` green, README с скриншотами |

**Легенда:** ⬜ не начато · 🔄 в работе · ✅ готово · ❌ блокер

**Готовность MVP:** 9 / 9

---

## Итерация 0 — Каркас проекта

- [x] `pyproject.toml` — зависимости: streamlit, sentence-transformers, numpy, pytest
- [x] `.gitignore` — `.venv/`, `data/index/`, `data/processed/`, raw CSV
- [x] Папки: `app/`, `scripts/`, `data/{raw,processed,index}/`, `tests/`, `doc/`
- [x] `app/config.py` — пути, `TOP_K`, `MIN_SCORE`, имя модели, параметры чанкинга

**Проверка:**
```bash
uv venv && uv sync
uv run python -c "import app.config; print(app.config.EMBEDDING_MODEL)"
```

---

## Итерация 1 — Данные с Kaggle

- [x] `scripts/prepare_datasets.py` — Kaggle CSV → `data/raw/datasets.json`
- [x] `data/raw/datasets.json` — 1000+ песен; поля `id`, `artist`, `title`, `album`, `text`
- [x] `data/raw/*.csv` в `.gitignore`

**Проверка:**
```bash
uv run python -c "
import json
d = json.load(open('data/raw/datasets.json', encoding='utf-8'))
print(len(d['datasets']), 'songs')
assert len(d['datasets']) >= 1000
"
```

---

## Итерация 2 — Ingestion

- [x] `scripts/ingest.py` — JSON → `data/processed/documents.jsonl`
- [x] Метаданные: `doc_id`, `artist`, `title`, `album`, `source_file`, очищенный `text`

**Проверка:**
```bash
uv run python scripts/ingest.py
# → documents.jsonl, строк = числу песен в datasets.json
```

---

## Итерация 3 — Chunking

- [x] `app/chunker.py` — нарезка по куплетам (`\n\n`), `max_chars=600`, `overlap=80`
- [x] Выход: `data/processed/chunks.jsonl`
- [x] `tests/test_chunking.py` — тесты на пустой текст, длинный куплет, overlap

**Проверка:**
```bash
uv run pytest tests/test_chunking.py -v
```

---

## Итерация 4 — Индекс (embeddings)

- [x] `scripts/build_index.py` — ingest + chunk + encode + save
- [x] Загрузка `sentence-transformers/all-MiniLM-L6-v2`
- [x] Сохранение: `embeddings.npy`, `chunks.jsonl`, `meta.json` (имя модели, размерность)

**Проверка:**
```bash
uv run python scripts/build_index.py
# → три файла в data/index/, shape матрицы выводится
```

---

## Итерация 5 — Retrieval

- [x] `app/retriever.py` — загрузка индекса и модели, кодирование запроса, top-k по cosine
- [x] Возврат: `text`, `doc_id`, `artist`, `title`, `score`
- [x] `scripts/check_retrieval.py` — smoke-check
- [x] `tests/test_retrieval.py` — k результатов, наличие doc_id, нормализованные scores

**Проверка:**
```bash
uv run python scripts/check_retrieval.py
uv run pytest tests/test_retrieval.py -v
```

---

## Итерация 6 — Demo-ответ

- [x] `app/prompts.py` — правила (только по контексту, отказ без данных)
- [x] `app/generator.py` — ответ из top-k + список источников + отказ при score < `MIN_SCORE`
- [x] `scripts/check_generator.py` — smoke-check

**Проверка:**
```bash
uv run python scripts/check_generator.py
# → релевантный запрос: текст + sources; negative: отказ
```

---

## Итерация 7 — Streamlit UI

- [x] `app/main.py` — поле вопроса, top-k фрагменты, ответ, источники
- [x] Sidebar с demo-вопросами
- [x] Сообщение, если индекс не собран

**Проверка:**
```bash
uv run streamlit run app/main.py
```

Demo-вопросы (минимум 3 + 1 negative):
1. «songs about heartbreak»
2. «something about rain and loneliness»
3. «road trip songs» (или другой semantic-запрос)
4. «what is the capital of France?» → отказ

---

## Итерация 8 — Тесты и README

- [x] 5+ тестов в `tests/` + 1 кастомный (`test_e2e.py`)
- [x] Корневой `README.md` — uv, build_index, streamlit, demo-вопросы, **скриншоты**
- [x] Раздел про улучшение (embeddings vs TF-IDF) в README

**Проверка:**
```bash
uv run pytest tests/ -v
# Должно быть 5+ зелёных тестов
```

---

## Критерий «MVP готов» (на оценку «отлично»)

- [x] Все итерации ✅
- [x] 1000+ песен в `datasets.json` или 1000+ чанков
- [x] 3 demo-ответа + 1 negative в UI
- [x] Скриншоты в README
- [x] 5+ тестов green + 1 кастомный
- [x] Реализовано улучшение: embeddings вместо TF-IDF (описано в README)
- [x] `doc/DATA.md` описывает источник, лицензию, что индексируется
