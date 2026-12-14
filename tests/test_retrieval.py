import sys

sys.path.insert(0, "streamlit_app")

from retrieval import chunk_pages, chunk_text, session_collection_name


def test_chunk_text_normalizes_whitespace_and_overlaps():
    chunks = chunk_text("  alpha   beta\n gamma ", chunk_size=12, overlap=3)
    assert chunks
    assert all("  " not in chunk for chunk in chunks)


def test_chunk_text_rejects_invalid_overlap():
    try:
        chunk_text("text", chunk_size=10, overlap=10)
    except ValueError:
        pass
    else:
        raise AssertionError("expected invalid overlap to raise")


def test_session_collection_name_is_safe_and_stable():
    first = session_collection_name("session-a")
    assert first == session_collection_name("session-a")
    assert first != session_collection_name("session-b")
    assert first.replace("_", "").isalnum()


def test_chunk_pages_preserves_page_numbers():
    chunks = chunk_pages(["page one text", "page two text"])
    assert {chunk["page"] for chunk in chunks} == {1, 2}
