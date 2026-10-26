from skipgram_model import SkipGramModel, compute_skipgram_loss
import torch


def test_skipgram_model():
    model = SkipGramModel(vocab_size=7, embedding_dim=3)
    center_ids = torch.tensor([4], dtype=torch.long)
    logits = model(center_ids)
    assert logits.shape == (1,7)

def test_skipgram_loss():
    model = SkipGramModel(vocab_size=7, embedding_dim=3)

    center_ids = torch.tensor([4], dtype=torch.long)
    context_ids = torch.tensor([3], dtype=torch.long)

    logits = model(center_ids)

    loss = compute_skipgram_loss(logits, context_ids)

    assert loss.shape == ()
    assert loss.item() > 0