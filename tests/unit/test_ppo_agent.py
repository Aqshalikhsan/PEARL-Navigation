import torch

from policy.ppo_agent import PEARLNavAgent


def make_cfg():
    return {
        "policy": {
            "lstm_hidden_dim": 256,
            "latent_dim": 256,
            "action_dim": 2,
            "action_scale": [2.5, 2.094],
            "actor_hidden": [256, 256],
            "critic_hidden": [256, 256],
        },
        "ppo": {},
    }


def test_agent_creation():
    agent = PEARLNavAgent(make_cfg())

    assert agent is not None


def test_depth_module_attachment():
    agent = PEARLNavAgent(make_cfg())

    assert agent.picmdr is None


def test_actor_exists():
    agent = PEARLNavAgent(make_cfg())

    assert agent.actor is not None


def test_critic_exists():
    agent = PEARLNavAgent(make_cfg())

    assert agent.critic is not None


def test_actor_forward():
    agent = PEARLNavAgent(make_cfg())

    x = torch.randn(4, 256)

    mean, log_std = agent.actor(x)

    assert mean.shape == (4, 2)
    assert log_std.shape == (4, 2)


def test_critic_forward():
    agent = PEARLNavAgent(make_cfg())

    x = torch.randn(4, 256)

    value = agent.critic(x)

    assert value.shape == (4,)