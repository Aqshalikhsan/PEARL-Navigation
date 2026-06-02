"""PEARL-Nav package setup."""
from setuptools import setup, find_packages

setup(
    name         = "pearl_nav",
    version      = "1.0.0",
    description  = "PEARL-Nav: Perception-Enhanced and Uncertainty-Aware "
                   "Reinforcement Learning for UAV Navigation",
    author       = "Aqshal Nur Ikhsan et al.",
    packages     = find_packages(),
    python_requires = ">=3.9",
    install_requires = [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",
        "gymnasium>=0.29.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "einops>=0.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.3.0",
    ],
    extras_require = {
        "sim":    ["airsim==1.8.1"],
        "deploy": ["pymavlink>=2.4.40", "pyserial>=3.5", "ffmpeg-python>=0.2.0"],
        "log":    ["tensorboard>=2.13.0", "wandb>=0.15.0"],
    },
)
