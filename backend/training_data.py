import torch


def create_skipgram_pairs(token_ids: list[int], window_size: int) -> list[tuple[int, int]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    skipgram_pairs = []
    for token_index in range(len(token_ids)):
        for i in range(1,window_size+1):
            if token_index-i>=0:
                skipgram_pairs.append((token_ids[token_index], token_ids[token_index-i]))
            if token_index+i<len(token_ids):
                skipgram_pairs.append((token_ids[token_index], token_ids[token_index+i]))
    return skipgram_pairs


def pairs_to_tensors(pairs: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    center_ids = []
    context_ids = []
    for (center_id, context_id) in pairs:
        center_ids.append(center_id)
        context_ids.append(context_id)

    center_tensors = torch.tensor(data=center_ids, dtype=torch.long)
    context_tensors = torch.tensor(data=context_ids, dtype=torch.long)

    return center_tensors, context_tensors