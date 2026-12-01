import torch
from tokenizer import encode
from tokenizer import build_vocab


def text_to_tensor(text: str, vocab: dict[str, int]) -> torch.Tensor:
    token_ids = encode(text, vocab)
    tokens = torch.tensor(data=token_ids, dtype=torch.long)
    return tokens


def create_embedding_layer(vocab_size: int, embedding_dim: int) -> torch.nn.Embedding:
    layer = torch.nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim, padding_idx=0)
    return layer



def compute_embedding_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss_function = torch.nn.MSELoss()
    loss = loss_function(predicted, target)
    return loss

