import torch

from policy.critic import Critic


def test_critic_forward():
    model = Critic()

    x = torch.randn(4, 256)

    value = model(x)

    assert value.shape == (4,)