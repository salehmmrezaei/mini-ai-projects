def build_vocab(text: str) -> dict[str, int]:
    vocab = {"<PAD>": 0, "<UNK>": 1}
    words = text.lower().split()
    for word in words:
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    if not text.strip():
        raise ValueError("text cannot be empty!")
    words = text.lower().split()
    encoded_list = []
    for word in words:
        token_id = vocab.get(word, vocab["<UNK>"])
        encoded_list.append(token_id)
    return encoded_list


def decode(token_ids: list[int], vocab: dict[str, int]) -> str:
    words = []
    id_to_word = {i: v for v, i in vocab.items()}

    for token_id in token_ids:
        if token_id not in id_to_word:
            raise ValueError("token is not defined in vocabulary!")
        words.append(id_to_word[token_id])
    
    decoded_text = " ".join(words)
    return decoded_text
