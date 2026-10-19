def split_text(text: str, chunk_size: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text.strip():
        raise ValueError("Text is empty")
    words=text.strip().split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        selected_words = words[i:i + chunk_size]
        chunk_text = " ".join(selected_words)
        chunks.append(chunk_text)
    return chunks


def split_text_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if overlap<0:
        raise ValueError("overlap must be non-negative")
    if not text.strip():
        raise ValueError("Text is empty")
    words = text.strip().split()
    chunks = []
    for i in range(0, len(words), chunk_size-overlap):
        selected_words = words[i:i+chunk_size]
        chunk_text = " ".join(selected_words)
        chunks.append(chunk_text)
        if i + chunk_size >= len(words):
            break
    return chunks