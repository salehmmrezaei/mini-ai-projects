from chunking import split_text, split_text_overlap
import pytest

def test_split_text():
    sample_text = "AI models learn from data"
    chunk_size = 2
    chunks = split_text(sample_text, chunk_size)
    assert chunks == ["AI models", "learn from", "data"]

def test_invalid_chunk_size():
    sample_text = "AI models learn from data"
    chunk_size = 0
    with pytest.raises(ValueError):
        split_text(sample_text, chunk_size)


def test_overlap_short_document():
    sample_text = "A B"
    chunk_size = 4
    overlap = 2
    chunks = split_text_overlap(sample_text, chunk_size, overlap)
    assert chunks == ["A B"]