import torch

class SkipGramModel(torch.nn.Module):

    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()

        self.embedding = torch.nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

        self.output_layer = torch.nn.Linear(in_features=embedding_dim, out_features= vocab_size)

    def forward(self, center_ids: torch.Tensor) -> torch.Tensor:

        embeddings = self.embedding(center_ids)

        output = self.output_layer(embeddings)

        return output

def compute_skipgram_loss(logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
    loss_function = torch.nn.CrossEntropyLoss()
    loss = loss_function(logits, context_ids)
    return loss