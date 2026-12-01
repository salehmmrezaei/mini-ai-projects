from embeddings import text_to_tensor, create_embedding_layer, compute_embedding_loss
from tokenizer import build_vocab
import torch
import pytest

def test_text_to_tensor():
    sample_text = "AI models learn"
    vocab = build_vocab(sample_text)
    tensor = text_to_tensor(text=sample_text, vocab=vocab)
    expected_result = torch.tensor([2, 3, 4], dtype=torch.long)
    assert tensor.shape == (3,)
    assert torch.equal(tensor, expected_result)
    assert tensor.dtype == torch.long


def test_embedding_layer():
    sample_text = "AI models learn"
    vocab = build_vocab(sample_text)
    tokens = text_to_tensor(text="ai models", vocab=vocab)
    layer = create_embedding_layer(len(vocab),3)
    vectors = layer(tokens)
    assert vectors.shape == (2, 3)
    assert layer.weight.shape == (5, 3)


def test_embedding_loss():
    predicted = torch.tensor([0.2, 0.8, -0.1])
    target = torch.tensor([1.0, 0.0, 0.0])
    loss = compute_embedding_loss(predicted=predicted, target=target)
    assert round(loss.item(), 2) == 0.43
    assert loss.item() == pytest.approx(0.43)
