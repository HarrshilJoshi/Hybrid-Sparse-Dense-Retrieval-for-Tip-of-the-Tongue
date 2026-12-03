import pytest
from retrievers.passage_chunker import chunk_text_by_words, create_article_passages

def test_chunk_text_empty():
    assert chunk_text_by_words("") == []
    assert chunk_text_by_words("   \n\t  ") == []

def test_chunk_text_short():
    text = "Word " * 50
    chunks = chunk_text_by_words(text, word_size=200, overlap=50)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 50

def test_chunk_text_overlap():
    words = [f"w{i}" for i in range(350)]
    text = " ".join(words)
    chunks = chunk_text_by_words(text, word_size=200, overlap=50)
    # Step = 200 - 50 = 150
    # Chunk 0: 0 to 200
    # Chunk 1: 150 to 350
    assert len(chunks) == 2
    c0_words = chunks[0].split()
    c1_words = chunks[1].split()
    assert len(c0_words) == 200
    assert len(c1_words) == 200
    assert c0_words[150:200] == c1_words[0:50]  # Check overlap

def test_create_article_passages_metadata():
    text = " ".join([f"token_{i}" for i in range(400)])
    passages = create_article_passages(
        doc_id="12345",
        title="Test Movie",
        text=text,
        word_size=200,
        overlap=50,
        prepend_title=True
    )
    assert len(passages) >= 2
    for idx, p in enumerate(passages):
        assert p["doc_id"] == "12345"
        assert p["title"] == "Test Movie"
        assert p["passage_idx"] == idx
        assert p["passage_id"] == f"12345_p{idx}"
        assert p["text"].startswith("Test Movie. token_")

def test_create_article_passages_max_passages_limit():
    text = " ".join([f"token_{i}" for i in range(1000)])
    passages = create_article_passages(
        doc_id="999",
        title="Epic Film",
        text=text,
        word_size=100,
        overlap=20,
        max_passages=3
    )
    assert len(passages) == 3

