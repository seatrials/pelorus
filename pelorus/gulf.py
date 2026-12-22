"""The southern Gulf Islands of British Columbia: real coast, depths, lights and tidal streams.

The data file is made by `tools/build_gulf_islands.py`; docs/data.md says where it comes from and how
far to trust it. NOT FOR NAVIGATION.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .marks import Mark, look_of
from .sailrl_world.current import CurrentModel

PLACES = {                              # chart centres, latitude and longitude
    "active_pass": (48.872, -123.310), "porlier_pass": (49.005, -123.580), "trincomali": (48.925, -123.470),
    "montague": (48.885, -123.400), "captain_passage": (48.820, -123.400), "ganges": (48.838, -123.455),
    "swanson_channel": (48.770, -123.320), "plumper_sound": (48.780, -123.215), "saturna": (48.785, -123.075),
    "sansum_narrows": (48.785, -123.560), "sidney": (48.665, -123.365), "satellite_channel": (48.725, -123.440),
}


@lru_cache(maxsize=1)
def region():
    """The packed data: height (0.1 m), streams (cm/s) and the metadata with the aids."""
    with np.load(Path(__file__).parent / "data/gulf_islands.npz") as z:
        return z["height_dm"], z["flow_cms"], json.loads(str(z["meta"]))


def to_xy(lat, lon):
    m = region()[2]
    return (lon - m["west"]) * m["m_lon"], (lat - m["south"]) * m["m_lat"]


def to_latlon(x, y):
    m = region()[2]
    return m["south"] + y / m["m_lat"], m["west"] + x / m["m_lon"]


def canadian(lat, lon):
    """Roughly which side of the border: the American lights are not in the data, so stay off that side."""
    if lat < 48.6914:
        return lon < -123.2675 + (48.6914 - lat) * 0.47
    if lat < 48.8311:
        return lon < -123.2675 + (lat - 48.6914) * 1.836
    return not (lat > 48.96 and lon > -123.12)              # Point Roberts


def marks_in(x0, y0, size, limit, rng):
    """The aids inside a chart, in chart coordinates. Lights are out of step with each other."""
    found = []
    for a in region()[2]["marks"]:
        x, y = a["x"] - x0, a["y"] - y0
        if 0 < x < size and 0 < y < size:
            kind, bands, height, width = look_of(a["name"], a["description"], a["focal"], a["range"])
            top = max(a["focal"] or 0, height)
            found.append(Mark(kind, a["name"], x, y, top, height, width, bands, a["code"], a["colour"],
                              a["period"] or 0.0, a["range"] or 3.0))
    found.sort(key=lambda m: -m.range)
    for m in found:
        m.phase = float(rng.uniform(0, 60))
    return found[:limit]


class TidalStream(CurrentModel):
    """A day of modelled surface streams (SalishSeaCast), from a random hour. A sailrl `CurrentModel`."""

    def __init__(self, x0, y0, scale=1.0, hour=None):
        super().__init__()
        self.x0, self.y0, self.scale, self.hour = x0, y0, float(scale), hour
        _, self.flow, meta = region()
        self.cell = meta["flow_cell"]
        self.start = 0.0

    def reset(self, rng, wind=None):
        super().reset(rng, wind)
        self.start = 3600.0 * float(rng.uniform(0, 24) if self.hour is None else self.hour)

    def velocity(self, x, y):
        f = self.flow
        _, nt, ny, nx = f.shape
        u = np.clip((np.asarray(x, float) + self.x0) / self.cell - 0.5, 0, nx - 1.001)
        v = np.clip((np.asarray(y, float) + self.y0) / self.cell - 0.5, 0, ny - 1.001)
        h = ((self.start + self.t) / 3600.0) % (nt - 1)
        k, i, j = int(h), v.astype(int), u.astype(int)
        a, b, c = h - k, v - i, u - j
        z = sum(wt * wi * wj * f[:, k + dk, i + di, j + dj]
                for dk, wt in ((0, 1 - a), (1, a)) for di, wi in ((0, 1 - b), (1, b)) for dj, wj in ((0, 1 - c), (1, c)))
        return z[0] * self.scale / 100, z[1] * self.scale / 100
