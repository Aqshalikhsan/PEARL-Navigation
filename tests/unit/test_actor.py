import torch

from policy.actor import Actor


def test_actor_forward():
    model = Actor()

    x = torch.randn(4, 256)

    mean, log_std = model(x)

    assert mean.shape == (4, 2)
    assert log_std.shape == (4, 2)


def test_actor_action():
    model = Actor()

    x = torch.randn(4, 256)

    action, log_prob, mean = model.get_action(x)

    assert action.shape == (4, 2)
    assert log_prob.shape == (4,)