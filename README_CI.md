# PEARL-Nav — GitHub Actions CI

Folder ini berisi test suite dan GitHub Actions workflow untuk memverifikasi
semua module PEARL-Nav **tanpa memerlukan AirSim/UE4.27 atau hardware fisik**.

## Struktur

```
.github/
  workflows/
    ci.yml                  ← Main CI workflow (9 jobs)

tests/
  conftest.py               ← Shared fixtures + AirSim stub
  test_onnx_export.py       ← ONNX export smoke tests

  unit/
    test_cnn_encoder.py     ← Stage 1 perception: ResNet encoder
    test_haauq.py           ← Stage 1 perception: HAA-UQ ViT + uncertainty
    test_lstm_belief.py     ← Stage 1 perception: LSTM temporal belief
    test_picmdr.py          ← Stage 2: PI-CMDR depth refinement
    test_ppo_agent.py       ← Stage 3 policy: PPO + Actor + Critic
    test_curriculum.py      ← Stage 3: LPC curriculum scheduler
    test_pget.py            ← Stage 3: PGET episode truncation
    test_reward.py          ← Reward function components

  integration/
    test_pipeline.py        ← Full CNN→HAA-UQ→LSTM→PI-CMDR→PPO pipeline

pytest.ini                  ← pytest config & custom markers
```

## CI Jobs

| Job | Apa yang diuji |
|-----|----------------|
| `lint` | flake8, black, isort |
| `install-deps` | Semua pip deps + key imports |
| `test-perception` | CNN encoder, HAA-UQ, LSTM, PI-CMDR |
| `test-policy` | PPO agent, Actor, Critic |
| `test-training-utils` | LPC curriculum, PGET truncation, Reward |
| `test-integration` | Full pipeline end-to-end (mocked env) |
| `test-onnx-export` | Export ke ONNX + onnxruntime inference |
| `validate-configs` | Semua `configs/*.yaml` valid YAML |
| `ci-summary` | Gate — semua job harus pass |

## Cara Pakai

### 1. Copy ke repository PEARL-Nav

```bash
cp -r .github/ tests/ pytest.ini  /path/to/PEARL-Nav/
```

### 2. Jalankan lokal

```bash
# Install deps (CPU torch untuk local testing)
pip install torch==2.1.0+cpu torchvision==0.16.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest pytest-cov onnx onnxruntime

# Run semua unit tests
pytest tests/unit/ -v

# Run tanpa tests yang butuh AirSim
pytest tests/ -m "not requires_airsim" -v

# Run dengan coverage
pytest tests/ -m "not requires_airsim" --cov=. --cov-report=html
```

### 3. Tandai test yang butuh AirSim

```python
import pytest

@pytest.mark.requires_airsim
def test_something_real():
    ...
```

Test ini akan **di-skip otomatis** di CI (`-m "not requires_airsim"`).

## Catatan Teknis

- **Torch versi CPU** digunakan di CI untuk menghindari biaya GPU runner.
  Training sebenarnya tetap butuh CUDA 11.8+.
- **AirSim di-mock** via `conftest.py` — tidak perlu UE4.27 binary.
- **pyserial, pymavlink, wandb** di-stub karena tidak relevan untuk unit tests.
- Coverage dikirim ke Codecov per-flag: `perception`, `policy`, `training`, `integration`.
