import pytest

import rag


def test_chunk_keeps_lines_whole():
    text = "Title\n" + "\n".join(f"line {i} " + "x" * 50 for i in range(40))
    lines = set(text.splitlines())
    for c in rag.chunk(text):
        for line in c.splitlines():
            assert line in lines or line == "..."


def test_chunks_have_title():
    text = "My Doc Title\n" + "\n".join("y" * 100 for _ in range(30))
    chunks = rag.chunk(text)
    assert len(chunks) > 1
    assert all(c.startswith("My Doc Title") for c in chunks)


def test_short_text_is_one_chunk():
    assert rag.chunk("Title\nshort line") == ["Title\nshort line"]


@pytest.mark.parametrize("msg", ["hi", "Hey!", "hello", "thanks", "thank you."])
def test_small_talk(msg):
    assert rag.small_talk(msg) is not None


def test_real_question_is_not_small_talk():
    assert rag.small_talk("when is the last day to drop a class") is None


@pytest.fixture(scope="module")
def col():
    return rag.build_index(rag.load_docs())


@pytest.mark.parametrize("q", ["where do i get a parking permit", "best pizza near campus"])
def test_off_topic_is_refused(col, q):
    text, sources = rag.answer(col, q)
    assert text == rag.OFF_TOPIC
    assert sources == []


def test_drop_question_finds_key_dates(col):
    hits = rag.search(col, "when is the last day to drop a class")
    assert any(meta["source"] == "key_dates_spring_2027.txt" for _, meta, _ in hits)
