"""
simple_sim — lightweight, dependency-free oil-palm navigation sandbox.

Provides SimpleNavEnv, a pure-NumPy stand-in for the AirSim/UE4.27 environment
so the *same* PEARL-Nav modules and training scripts can be exercised without a
simulator. Only the environment differs; all perception / policy / training code
is reused unchanged. Not for reproducing paper results.
"""

from .env import SimpleNavEnv

__all__ = ["SimpleNavEnv"]
