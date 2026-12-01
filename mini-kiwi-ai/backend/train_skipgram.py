import torch

from embeddings import text_to_tensor
from tokenizer import build_vocab, encode
from training_data import create_skipgram_pairs, pairs_to_tensors
from skipgram_model import SkipGramModel, compute_skipgram_loss

torch.manual_seed(42)

# Step 1: Prepare data
text = "AI models learn from data"
vocab = build_vocab(text)
token_ids = encode(text, vocab)

pairs = create_skipgram_pairs(token_ids, window_size=1)
center_ids, context_ids = pairs_to_tensors(pairs)

# Step 2: Create model
model = SkipGramModel(
    vocab_size=len(vocab),
    embedding_dim=3
)


optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Step 3: Train for 500 epochs
for epoch in range(500):

    optimizer.zero_grad()
    predicted = model(center_ids)
    loss = compute_skipgram_loss(predicted, context_ids)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}: loss = {loss.item():.4f}")

learn_tensor = text_to_tensor("learn", vocab)
with torch.no_grad():
    logits = model(learn_tensor)
    probabilities = torch.softmax(logits, dim=1)
    print(probabilities)
    learn_vector = model.embedding.weight[vocab["learn"]]
    vectors = {}
    for word in ["learn", "models", "from"]:
        vectors[word] = model.embedding.weight[vocab[word]]
        print(word, vectors[word].detach(), vectors[word].shape)

    sim_learn_models = torch.nn.functional.cosine_similarity(
        vectors["learn"],
        vectors["models"],
        dim=0
    )
    sim_learn_from = torch.nn.functional.cosine_similarity(
        vectors["learn"],
        vectors["from"],
        dim=0
    )
    sim_models_from = torch.nn.functional.cosine_similarity(
        vectors["models"],
        vectors["from"],
        dim=0
    )

    print(sim_learn_models)
    print(sim_learn_from)
    print(sim_models_from)