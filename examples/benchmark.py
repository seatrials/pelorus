"""How the baseline navigators do, by area and weather.

    python examples/benchmark.py                               # about a minute
    python examples/benchmark.py --episodes 100 --weather fog night
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pelorus import PelorusEnv
from pelorus.navigators import NAVIGATORS


def episode(job):
    who, area, weather, seed = job
    env = PelorusEnv(area=area, weather=weather, obs_mode="sightings", dt=0.5 if weather == "night" else 1.0)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    navigator = NAVIGATORS[who]().reset(obs) if who in NAVIGATORS else None
    errors, done = [], False
    while not done:
        action = navigator.act(obs) if navigator else rng.uniform(-1, 1, 4)
        if navigator:                                       # where it thought it was, against where it was
            errors.append(np.hypot(*(navigator.state[:2] - np.array(info["truth"]["position"]))))
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return who, area, weather, info["outcome"], info["truth"]["time"], np.median(errors) if errors else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--area", nargs="+", default=["gulf_islands", "procedural"])
    p.add_argument("--weather", nargs="+", default=["clear", "random", "fog", "night"])
    p.add_argument("--who", nargs="+", default=["random", *NAVIGATORS])
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    jobs = [(w, a, k, s) for a in args.area for k in args.weather for w in args.who for s in range(args.episodes)]
    began = time.time()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(episode, jobs, chunksize=4))
    print("| area | weather | navigator | arrived | aground | off the chart | out of time | minutes | plot error, m |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for a in args.area:
        for k in args.weather:
            for w in args.who:
                r = [x for x in rows if x[:3] == (w, a, k)]
                share = [np.mean([x[3] == o for x in r]) for o in ("arrived", "aground", "off the chart", "out of time")]
                took = [x[4] / 60 for x in r if x[3] == "arrived"]
                print(f"| {a} | {k} | {w} | " + " | ".join(f"{s:.0%}" for s in share)
                      + f" | {np.mean(took) if took else float('nan'):.1f} | {np.median([x[5] for x in r]):.0f} |")
    print(f"\n{len(jobs)} passages in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
