"""Streamlit UI: вопрос -> найденные фрагменты -> ответ -> источники."""

import streamlit as st

from app.config import (
    EMBEDDINGS_NPY,
    INDEX_CHUNKS_JSONL,
    INDEX_META_JSON,
    MIN_SCORE,
    TOP_K,
)
from app.generator import ask
from app.retriever import Retriever

DEMO_QUESTIONS = [
    "songs about heartbreak",
    "something about rain and loneliness",
    "road trip and freedom",
    "what is the capital of France?",
]


def index_exists() -> bool:
    return all(p.exists() for p in (EMBEDDINGS_NPY, INDEX_CHUNKS_JSONL, INDEX_META_JSON))


@st.cache_resource
def load_retriever() -> Retriever:
    return Retriever()


def render_chunk(i: int, src: dict, expanded: bool = True) -> None:
    label = (
        f"[{i}] «{src['title']}» — {src['artist']} · "
        f"doc_id={src['doc_id']} · score={src['score']:.4f}"
    )
    with st.expander(label, expanded=expanded):
        if src.get("album"):
            st.caption(f"Альбом: {src['album']}")
        st.text(src["text"])


def render_fragments(sources: list[dict]) -> None:
    st.subheader("Найденные фрагменты (top-k)")
    if not sources:
        st.info("Фрагменты не найдены.")
        return
    for i, src in enumerate(sources, 1):
        render_chunk(i, src, expanded=src["score"] >= MIN_SCORE)


def render_sources(sources: list[dict]) -> None:
    st.subheader("Источники")
    if not sources:
        st.info("Источники отсутствуют.")
        return
    relevant = [s for s in sources if s["score"] >= MIN_SCORE]
    if not relevant:
        st.info("Релевантных источников не найдено (score < MIN_SCORE).")
        return
    for i, src in enumerate(relevant, 1):
        render_chunk(i, src, expanded=False)


def main() -> None:
    st.set_page_config(page_title="RAG Songs", layout="wide")
    st.title("RAG Songs — поиск песен по смыслу")
    st.caption(
        "Семантический поиск по лирике через sentence-transformers; "
        "ответ — только из найденных фрагментов, с источниками."
    )

    if not index_exists():
        st.error(
            "Индекс не собран. Сначала выполните:\n\n"
            "`uv run python scripts/prepare_datasets.py`\n\n"
            "`uv run python scripts/build_index.py`"
        )
        st.stop()

    st.sidebar.header("Demo-вопросы")
    st.sidebar.caption("Кликните, чтобы подставить запрос.")
    for q in DEMO_QUESTIONS:
        if st.sidebar.button(q, use_container_width=True):
            st.session_state["question"] = q

    question = st.text_input("Ваш вопрос (на английском работает лучше всего)", key="question")

    if st.button("Спросить", type="primary"):
        if not question.strip():
            st.warning("Введите вопрос.")
            st.stop()

        with st.spinner("Считаю эмбеддинг и ищу..."):
            result = ask(question.strip(), k=TOP_K, retriever=load_retriever())

        render_fragments(result["sources"])

        st.subheader("Ответ")
        st.text(result["answer"])

        render_sources(result["sources"])


if __name__ == "__main__":
    main()
