"""Take the wheel yourself: the view, the compass, the stopwatch and the chart. No position.

    pip install -e '.[play]'
    python examples/play.py                                    # somewhere in the Gulf Islands
    python examples/play.py --place active_pass --weather fog
    python examples/play.py --area procedural --weather night

left / right   wheel (springs back)          up / down   throttle, 5 % a press
A / D          turn your head                 S           look ahead
space          zero the stopwatch             T           give up: show where you are
R              another passage                Esc         quit
"""

import argparse

import numpy as np

from pelorus import PelorusEnv
from pelorus.bridge import Bridge
from pelorus.gulf import PLACES
from pelorus.weather import PRESETS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area", default="gulf_islands", choices=["gulf_islands", "procedural"])
    p.add_argument("--place", choices=sorted(PLACES))
    p.add_argument("--weather", default="random", choices=[*PRESETS, "random"])
    p.add_argument("--seed", type=int)
    p.add_argument("--speed", type=float, default=4.0, help="times real time")
    args = p.parse_args()
    import pygame

    env = PelorusEnv(area=args.area, place=args.place, weather=args.weather, obs_mode="sightings", dt=0.5, max_time=7200)
    bridge = Bridge(env)
    env.reset(seed=args.seed)
    throttle, truth, outcome = 0.0, False, "under way"
    while True:
        bridge.show(bridge.draw(truth=truth), 2 * args.speed)
        press = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                bridge.close()
                return
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_r:
                env.reset()
                bridge.new_chart()
                throttle, truth, outcome = 0.0, False, "under way"
            throttle += 0.05 * ((e.key == pygame.K_UP) - (e.key == pygame.K_DOWN))
            press |= e.key == pygame.K_SPACE
            truth |= e.key == pygame.K_t
        throttle = float(np.clip(throttle, 0, 1))
        if outcome != "under way":
            continue
        keys = pygame.key.get_pressed()
        look = float(keys[pygame.K_d]) - float(keys[pygame.K_a])
        if keys[pygame.K_s]:
            look = float(np.clip(-env.pelorus / (np.radians(60) * env.dt), -1, 1))
        action = [float(keys[pygame.K_RIGHT]) - float(keys[pygame.K_LEFT]), 2 * throttle - 1, look, 1.0 if press else -1.0]
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            outcome, truth = info["outcome"], True
            pygame.display.set_caption(f"pelorus: {outcome} after {info['truth']['time'] / 60:.1f} min. R for another passage")


if __name__ == "__main__":
    main()
