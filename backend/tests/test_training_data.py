from training_data import create_skipgram_pairs, pairs_to_tensors
import torch

def test_skipgram_pairs():
    token_ids = [2, 3, 4, 5, 6]
    window_size = 1
    pairs = create_skipgram_pairs(token_ids=token_ids, window_size=window_size)
    expected = [
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 3),
    (4, 5),
    (5, 4),
    (5, 6),
    (6, 5)
]
    assert pairs == expected


def test_pairs_to_tensors():
    pairs = [
        (2, 3),
        (3, 2),
        (3, 4),
        (4, 3),
        (4, 5),
        (5, 4),
        (5, 6),
        (6, 5)
    ]
    center_tensors, context_tensors = pairs_to_tensors(pairs=pairs)
    assert center_tensors.shape == torch.Size([8])
    assert context_tensors.shape == torch.Size([8])
    assert center_tensors.dtype == torch.long
    assert context_tensors.dtype == torch.long
    assert torch.equal(center_tensors, torch.tensor(data=[2,3,3,4,4,5,5,6], dtype=torch.long))
    assert torch.equal(context_tensors, torch.tensor(data=[3,2,4,3,5,4,6,5], dtype=torch.long))

    