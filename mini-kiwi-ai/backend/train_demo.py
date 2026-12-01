import torch
from embeddings import compute_embedding_loss, create_embedding_layer


layer = create_embedding_layer(5, 3)
optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
tokens = torch.tensor([2], dtype=torch.long)
target = torch.tensor([[1.0, 0.0, 0.0]])

for i in range(10):
    optimizer.zero_grad()
    predicted = layer(tokens)
    loss = compute_embedding_loss(predicted=predicted, target=target)
    loss.backward()
    optimizer.step()
    print(f"Step {i + 1}: loss = {loss.item():.4f}")

with torch.no_grad():
    final_prediction = layer(tokens)
    final_loss = compute_embedding_loss(
        final_prediction,
        target
    )

print(f"Final loss after all updates: {final_loss.item():.4f}")