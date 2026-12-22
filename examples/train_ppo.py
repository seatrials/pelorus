"""Train a recurrent PPO policy (sb3-contrib). A starting point, not a tuned result.

    pip install -e '.[rl]'
    python examples/train_ppo.py --steps 2000000 --envs 8                     # from sightings
    python examples/train_ppo.py --obs pixels --steps 10000000 --envs 16      # from the view and the chart

The boat's position is never observed, so the policy needs memory: hence the LSTM.
"""

import argparse
from pathlib import Path

import numpy as np
from gymnasium import ObservationWrapper, spaces

from pelorus import PelorusEnv


class Inputs(ObservationWrapper):
    """The stopwatch in minutes; without pixels, the chart picture goes too (its labels stay)."""

    def __init__(self, env):
        super().__init__(env)
        keep = dict(env.observation_space.spaces)
        if env.obs_mode == "sightings":
            keep.pop("chart")
        self.observation_space = spaces.Dict(keep)

    def observation(self, obs):
        obs = {k: obs[k] for k in self.observation_space.spaces}
        obs["stopwatch"] = (obs["stopwatch"] / 60).astype(np.float32)
        return obs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--obs", default="sightings", choices=["sightings", "pixels"])
    p.add_argument("--area", default="gulf_islands", choices=["gulf_islands", "procedural"])
    p.add_argument("--place")
    p.add_argument("--weather", default="random")
    p.add_argument("--chart-seed", type=int, help="keep one chart and one passage: much easier")
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/ppo"))
    args = p.parse_args()
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def make():
        return Inputs(PelorusEnv(obs_mode=args.obs, area=args.area, place=args.place, weather=args.weather,
                                 chart_seed=args.chart_seed))

    envs = make_vec_env(make, args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv if args.envs > 1 else None)
    model = RecurrentPPO("MultiInputLstmPolicy", envs, n_steps=256, batch_size=256, gamma=0.997, ent_coef=0.002,
                         learning_rate=2.5e-4, seed=args.seed, verbose=1)
    model.learn(args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    envs.close()


if __name__ == "__main__":
    main()
