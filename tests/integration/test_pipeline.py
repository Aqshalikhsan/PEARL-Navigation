"""
Integration tests for PEARL-Nav modules.

These tests validate that the current implementations of:

CNNEncoder
HAAUQ
LSTMBelief
LPCScheduler
PGETMonitor

can run together without AirSim or Unreal Engine.
"""

import numpy as np
import pytest
import torch


class TestPerceptionPipeline:
    """
    CNN -> HAAUQ -> LSTMBelief
    """

    @pytest.fixture(autouse=True)
    def setup(self):

        from perception.cnn_encoder import CNNEncoder
        from perception.haauq import HAAUQ
        from perception.lstm_belief import LSTMBelief

        self.cnn = CNNEncoder(
            backbone="resnet18",
            pretrained=False,
            embed_dim=256,
            num_scales=3,
        ).eval()

        self.haauq = HAAUQ(
            embed_dim=256,
            num_heads=8,
            num_layers=2,
            num_scales=3,
        ).eval()

        self.lstm = LSTMBelief(
            embed_dim=256,
            depth_dim=64,
            latent_dim=256,
            lstm_hidden=256,
        ).eval()

    def test_pipeline_outputs_state(self):

        frame = torch.rand(
            1,
            3,
            224,
            224,
        )

        depth_descriptor = torch.rand(
            1,
            64,
        )

        with torch.no_grad():

            features = self.cnn(frame)

            Z_t, sigma_t, logits = self.haauq(
                features
            )

            state, hidden, delta_h = self.lstm(
                Z_t,
                depth_descriptor,
                sigma_t,
            )

        assert state.shape == (
            1,
            256,
        )

        assert torch.isfinite(
            state
        ).all()

        assert torch.isfinite(
            delta_h
        ).all()

    def test_pipeline_batch_consistent(self):

        frame = torch.rand(
            4,
            3,
            224,
            224,
        )

        depth_descriptor = torch.rand(
            4,
            64,
        )

        with torch.no_grad():

            features = self.cnn(frame)

            Z_t, sigma_t, logits = self.haauq(
                features
            )

            state, hidden, delta_h = self.lstm(
                Z_t,
                depth_descriptor,
                sigma_t,
            )

        assert state.shape == (
            4,
            256,
        )

        assert delta_h.shape == (
            4,
        )


class TestCurriculumAndPGETIntegration:
    """
    LPC + PGET interaction.
    """

    def test_curriculum_adapts_over_episodes(self):

        from training.curriculum import LPCScheduler
        from training.pget import PGETMonitor

        cfg = {
            "lpc": {
                "enabled": True,
                "tau_low": 0.3,
                "tau_high": 0.7,
                "alpha": 0.05,
                "kappa_min": 0.0,
                "kappa_max": 1.0,
                "kappa_init": 0.5,
                "lambda_d": 0.5,
            },
            "pget": {
                "enabled": True,
                "truncation_threshold": 0.8,
                "belief_drift_weight": 0.1,
                "consecutive_k": 3,
            },
        }

        lpc = LPCScheduler(cfg)
        pget = PGETMonitor(cfg)

        kappas = []

        for episode in range(20):

            for step in range(10):

                ambiguity = min(
                    0.1 + episode * 0.03,
                    1.0,
                )

                drift = abs(
                    np.random.randn() * 0.1
                )

                pget.step(
                    A_t=ambiguity,
                    delta_h=drift,
                )

                lpc.record(
                    ambiguity
                )

            kappas.append(
                lpc.step()
            )

        assert len(kappas) == 20

        assert all(
            np.isfinite(k)
            for k in kappas
        )

    def test_pget_trigger(self):

        from training.pget import PGETMonitor

        cfg = {
            "pget": {
                "enabled": True,
                "truncation_threshold": 0.8,
                "belief_drift_weight": 0.1,
                "consecutive_k": 3,
            }
        }

        pget = PGETMonitor(cfg)

        assert not pget.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert not pget.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert pget.step(
            A_t=1.0,
            delta_h=0.0,
        )

    def test_lpc_state_dict(self):

        from training.curriculum import LPCScheduler

        cfg = {
            "lpc": {
                "enabled": True,
                "tau_low": 0.3,
                "tau_high": 0.7,
                "alpha": 0.05,
                "kappa_init": 0.5,
            }
        }

        lpc = LPCScheduler(cfg)

        state = lpc.state_dict()

        assert "kappa" in state

        lpc.load_state_dict(
            {"kappa": 0.75}
        )

        assert np.isclose(
            lpc.kappa,
            0.75,
        )


class TestAgentConstruction:
    """
    Ensure PEARLNavAgent can be instantiated.
    """

    def test_agent_creation(self):

        from policy.ppo_agent import PEARLNavAgent

        cfg = {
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

        agent = PEARLNavAgent(cfg)

        assert agent is not None

        assert agent.actor is not None

        assert agent.critic is not None