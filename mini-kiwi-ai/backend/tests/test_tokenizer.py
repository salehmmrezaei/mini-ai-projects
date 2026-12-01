from tokenizer import build_vocab, encode, decode
import pytest


def test_build_vocab():
    sample_text = "AI models learn AI"
    vocabs = build_vocab(sample_text)
    assert vocabs["<PAD>"] == 0
    assert vocabs["<UNK>"] == 1
    assert vocabs["ai"] == 2
    assert vocabs["models"] == 3
    assert vocabs["learn"] == 4
    assert len(vocabs) == 5

def test_encoding_known_words():
    sample_text = "AI models learn AI"
    vocabs = build_vocab(sample_text)
    encoded_list = encode(sample_text, vocabs)
    assert encoded_list[0] == 2
    assert encoded_list[1] == 3
    assert encoded_list[2] == 4
    assert encoded_list[3] == 2
    assert len(encoded_list) == 4


def test_encoding_unknown_words():
    sample_text_vocab = "AI models learn AI"
    vocabs = build_vocab(sample_text_vocab)
    sample_text_encode = "AI models understand Python"
    encoded_list = encode(sample_text_encode, vocabs)
    assert encoded_list[0] == 2
    assert encoded_list[1] == 3
    assert encoded_list[2] == 1
    assert encoded_list[3] == 1
    assert len(encoded_list) == 4


def test_decode():
    sample_text = "AI models learn AI"
    vocab = build_vocab(sample_text)
    sample_token_ids = [2, 3, 4]
    decoded_text = decode(sample_token_ids, vocab)
    assert decoded_text == "ai models learn"


def test_decode_invalid_token():
    sample_text = "AI models learn AI"
    vocab = build_vocab(sample_text)
    sample_token_ids = [2, 99, 4]
    with pytest.raises(ValueError):
        decode(sample_token_ids, vocab)
