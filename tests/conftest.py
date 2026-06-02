"""
Shared pytest fixtures and AirSim mock for PEARL-Nav CI.
All tests run without a live AirSim/UE4.27 connection.
"""

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch


# ──────────────────────────────────────────────────────────
# AirSim stub — prevents ImportError in CI (no AirSim binary)
# ──────────────────────────────────────────────────────────
def _make_airsim_stub():
    airsim = types.ModuleType("airsim")

    class ImageRequest:
        def __init__(self, camera, img_type, pixels_as_float=False, compress=False):
            pass

    class ImageType:
        Scene = 0
        DepthPerspective = 2

    class Vector3r:
        def __init__(self, x=0, y=0, z=0):
            self.x_val, self.y_val, self.z_val = x, y, z

    class YawMode:
        def __init__(self, is_rate=True, yaw_or_rate=0):
            self.is_rate = is_rate
            self.yaw_or_rate = yaw_or_rate

    class MultirotorClient(MagicMock):
        pass

    airsim.ImageRequest = ImageRequest
    airsim.ImageType = ImageType
    airsim.Vector3r = Vector3r
    airsim.YawMode = YawMode
    airsim.MultirotorClient = MultirotorClient
    airsim.to_eularian_angles = lambda q: (0.0, 0.0, 0.0)
    return airsim


sys.modules.setdefault("airsim", _make_airsim_stub())

# Also stub heavy optional deps that may be absent in CPU CI
for _mod in [
    "pymavlink",
    "pymavlink.dialects",
    "pymavlink.dialects.v20",
    "pymavlink.dialects.v20.ardupilotmega",
    "serial",
    "wandb",
]:
    sys.modules.setdefault(_mod, MagicMock())


# ──────────────────────────────────────────────────────────
# Common fixtures
# ──────────────────────────────────────────────────────────
@pytest.fixture()
def device():
    return torch.device("cpu")


@pytest.fixture()
def batch_rgb():
    """Batch of 2 random RGB frames (B, C, H, W) = (2, 3, 480, 640)."""
    return torch.rand(2, 3, 480, 640)


@pytest.fixture()
def single_rgb():
    """Single RGB frame (1, 3, 480, 640)."""
    return torch.rand(1, 3, 480, 640)


@pytest.fixture()
def dummy_depth():
    """Single depth map (1, 1, 480, 640)."""
    return torch.rand(1, 1, 480, 640) * 10.0  # 0–10 m


@pytest.fixture()
def state_dim():
    return 512


@pytest.fixture()
def action_dim():
    return 2  # [v_x, omega_z]


@pytest.fixture()
def dummy_state(state_dim):
    return torch.rand(1, state_dim)


@pytest.fixture()
def dummy_state_batch(state_dim):
    return torch.rand(8, state_dim)
