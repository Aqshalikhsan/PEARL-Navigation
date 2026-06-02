import torch

from perception.haauq import HAAUQ


def test_haauq_forward():
    model = HAAUQ()

    feats = [
        torch.randn(2, 256, 56, 56),
        torch.randn(2, 256, 28, 28),
        torch.randn(2, 256, 14, 14),
    ]

    z, sigma, logits = model(feats)

    assert z.shape == (2, 256)
    assert sigma.shape == (2, 256)
    assert logits.shape[0] == 2