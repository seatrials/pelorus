"""Draw the pictures in docs/: python tools/make_pictures.py"""

from pathlib import Path

import numpy as np
from PIL import Image

from pelorus import PelorusEnv

DOCS = Path(__file__).parent.parent / "docs"


def views():
    """One stretch of water on eight days."""
    tiles = []
    for name in ("clear", "golden", "overcast", "hazy", "fog", "rain", "dusk", "night"):
        env = PelorusEnv(place="active_pass", weather=name, wind_from=315, dt=0.25)
        env.reset(seed=3)
        best = None
        for _ in range(40):                                 # at night, wait for the light to flash
            frame = env.look(env.boat.heading + np.radians(28), size=(150, 480), fov=np.radians(80))
            if best is None or frame.max() > best.max():
                best = frame
            if name != "night":
                break
            env.t += 0.25
        tiles.append(best)
    rows = [np.concatenate(tiles[k:k + 2], axis=1) for k in range(0, 8, 2)]
    Image.fromarray(np.concatenate(rows)).save(DOCS / "days.png")


def bridge():
    from pelorus.navigators import Pilot
    env = PelorusEnv(render_mode="rgb_array", obs_mode="sightings", place="active_pass", weather="clear")
    obs, _ = env.reset(seed=3)
    pilot = Pilot().reset(obs)
    for _ in range(75):
        obs = env.step(pilot.act(obs))[0]
    Image.fromarray(env.render()).save(DOCS / "bridge.png")


if __name__ == "__main__":
    bridge()
    views()
