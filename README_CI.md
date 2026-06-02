# PEARL-Nav — GitHub Actions CI

This directory contains the test suite and GitHub Actions workflow used to verify all PEARL-Nav modules **without requiring AirSim, Unreal Engine 4.27, or physical hardware**.

## Project Structure

```text
.github/
  workflows/
    ci.yml                  ← Main CI workflow (9 jobs)

tests/
  conftest.py               ← Shared fixtures and AirSim stubs
  test_onnx_export.py       ← ONNX export smoke tests

  unit/
    test_cnn_encoder.py     ← Stage 1 Perception: ResNet encoder
    test_haauq.py           ← Stage 1 Perception: HAA-UQ Vision Transformer + uncertainty estimation
    test_lstm_belief.py     ← Stage 1 Perception: Temporal belief modeling with LSTM
    test_picmdr.py          ← Stage 2: PI-CMDR depth refinement
    test_ppo_agent.py       ← Stage 3 Policy: PPO, Actor, and Critic
    test_curriculum.py      ← Stage 3: LPC curriculum scheduler
    test_pget.py            ← Stage 3: PGET episode truncation
    test_reward.py          ← Reward function components

  integration/
    test_pipeline.py        ← Full CNN → HAA-UQ → LSTM → PI-CMDR → PPO pipeline

pytest.ini                  ← Pytest configuration and custom markers
```

## CI Jobs

| Job                   | Purpose                                                        |
| --------------------- | -------------------------------------------------------------- |
| `lint`                | Run flake8, black, and isort checks                            |
| `install-deps`        | Install dependencies and verify critical imports               |
| `test-perception`     | Test CNN Encoder, HAA-UQ, LSTM Belief, and PI-CMDR             |
| `test-policy`         | Test PPO Agent, Actor, and Critic                              |
| `test-training-utils` | Test LPC Curriculum, PGET Truncation, and Reward modules       |
| `test-integration`    | End-to-end pipeline testing using a mocked environment         |
| `test-onnx-export`    | Export models to ONNX and validate inference with ONNX Runtime |
| `validate-configs`    | Validate all `configs/*.yaml` files                            |
| `ci-summary`          | Final gate — all previous jobs must pass                       |

## Usage

### 1. Copy Files into the PEARL-Nav Repository

```bash
cp -r .github/ tests/ pytest.ini /path/to/PEARL-Nav/
```

### 2. Run Locally

```bash
# Install dependencies (CPU-only PyTorch for local testing)
pip install torch==2.1.0+cpu torchvision==0.16.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt pytest pytest-cov onnx onnxruntime

# Run all unit tests
pytest tests/unit/ -v

# Run all tests except those requiring AirSim
pytest tests/ -m "not requires_airsim" -v

# Run tests with coverage reporting
pytest tests/ -m "not requires_airsim" --cov=. --cov-report=html
```

### 3. Mark Tests That Require AirSim

```python
import pytest

@pytest.mark.requires_airsim
def test_real_airsim_feature():
    ...
```

These tests will be **automatically skipped** in CI using:

```bash
pytest -m "not requires_airsim"
```

## Technical Notes

* **CPU-only PyTorch** is used in CI to avoid GPU runner costs. Actual training still requires CUDA 11.8 or later.
* **AirSim is fully mocked** through `conftest.py`; no Unreal Engine 4.27 binaries are required.
* **pyserial**, **pymavlink**, and **wandb** are stubbed because they are not relevant for unit testing.
* Coverage reports are uploaded to Codecov using separate flags: `perception`, `policy`, `training`, and `integration`.

## CI Goals

The CI pipeline is designed to ensure that:

* Core perception modules function correctly.
* Policy and reinforcement learning components remain stable.
* Curriculum learning and episode truncation logic behave as expected.
* ONNX export compatibility is maintained.
* Configuration files remain valid.
* End-to-end integration works without requiring simulation software or hardware dependencies.

This allows contributors to validate changes quickly and reliably before deploying to AirSim or real-world UAV platforms.
