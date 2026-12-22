"""pelorus: coastal navigation by eye, with a stopwatch, a compass and a chart."""

from gymnasium.envs.registration import register

from .env import PelorusEnv

__version__ = "0.1.0"
__all__ = ["PelorusEnv"]

register(id="Pelorus-v0", entry_point="pelorus.env:PelorusEnv")
