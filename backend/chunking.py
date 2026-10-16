def split_text(text: str, chunk_size: int) -> list[str]:
    assert chunk_size > 0
    if not text.strip():
        raise ValueError("Text is empty")
    words=text.strip().split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        selected_words = words[i:i + chunk_size]
        chunk_text = " ".join(selected_words)
        chunks.append(chunk_text)
    return chunks