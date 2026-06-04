"""Тесты chunking: нарезка по куплетам, max_chars, overlap."""

from app.chunker import chunk_document, chunk_text, split_stanzas


def test_split_stanzas_skips_empty():
    text = "первый куплет\n\n\n\nвторой куплет\n\n   \n\nтретий"
    assert split_stanzas(text) == ["первый куплет", "второй куплет", "третий"]


def test_chunk_text_empty_returns_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n\n   ") == []


def test_chunk_text_short_text_one_chunk():
    text = "Короткий куплет про дождь."
    chunks = chunk_text(text, max_chars=600, overlap=80)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long_text_respects_max_chars():
    long = "ABCDE" * 200  # 1000 символов без переносов
    chunks = chunk_text(long, max_chars=300, overlap=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 300


def test_chunk_text_two_stanzas_each_fits():
    text = "First stanza about love.\n\nSecond stanza about dreams."
    chunks = chunk_text(text, max_chars=100, overlap=10)
    joined = " ".join(chunks)
    assert "First stanza" in joined
    assert "Second stanza" in joined


def test_chunk_document_carries_metadata():
    doc = {
        "doc_id": "42",
        "artist": "Test Artist",
        "title": "Test Song",
        "album": "Test Album",
        "text": "Куплет один.\n\nКуплет два.",
    }
    chunks = chunk_document(doc)
    assert len(chunks) >= 1
    for c in chunks:
        assert c["doc_id"] == "42"
        assert c["artist"] == "Test Artist"
        assert c["title"] == "Test Song"
        assert c["chunk_id"].startswith("42_")
