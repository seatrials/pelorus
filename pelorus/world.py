"""The place: a chart's worth of the real Gulf Islands, or islands drawn afresh from a seed.

x = east, y = north, metres from the south-west corner of the chart (seastate's axes). Bearings and
headings are a navigator's: clockwise from true north, in radians. Heights are metres above mean sea
level, negative below it. The water level does not change with the tide; the streams do.
"""

from dataclasses import dataclass, field

import numpy as np

from . import gulf
from .marks import BLACK, CARDINAL_BANDS, GREEN, GREEN_HILL, GREY, RED, WHITE, Mark
from .routing import distance_field, fill, grow

CELL = 20.0                # m, terrain
CELLS = (256, 384, 512)    # sizes a chart can have
SAFE_DEPTH = 2.5           # m, the chart's shoal tint and the limit for a safe route
MAX_MARKS = 32
AREAS = ("gulf_islands", "procedural")

# Procedural lights copy the pattern of the real ones: (bands, code, colour, period, range).
STYLES = [((WHITE,), "Fl", "W", 4, 7), ((RED, WHITE, WHITE), "Q", "R", 1, 4), ((GREEN, WHITE, WHITE), "Fl", "G", 4, 5),
          ((WHITE,), "Fl(3)", "W", 12, 8), ((RED, WHITE, WHITE), "Fl", "R", 4, 5), ((RED,), "Fl", "W", 15, 17),
          ((WHITE, BLACK), "Fl(2)", "W", 6, 10), ((GREEN, WHITE, WHITE), "Q", "G", 1, 4)]
CARDINAL_LIGHTS = {"north": ("Q", 1), "east": ("Q(3)", 10), "south": ("Q(6)", 15), "west": ("Q(9)", 15)}


@dataclass
class World:
    name: str
    cells: int                      # the chart is cells x cells of CELL metres
    terrain: np.ndarray             # 0.1 m steps, [row, col], row 0 = south; may reach beyond the chart
    x0: float = 0.0                 # where the chart's corner is in `terrain`, m
    y0: float = 0.0
    variation: float = 0.0          # rad, east positive
    marks: list = field(default_factory=list)

    @property
    def size(self):
        return self.cells * CELL

    def height_at(self, x, y):
        """Bilinear height. Real terrain goes on past the chart; drawn islands stop in deep water."""
        h, (rows, cols) = self.terrain.ravel(), self.terrain.shape
        u, v = (np.asarray(x) + self.x0) / CELL - 0.5, (np.asarray(y) + self.y0) / CELL - 0.5
        cu, cv = np.clip(u, 0, cols - 1.01), np.clip(v, 0, rows - 1.01)
        i, j = cv.astype(np.int32), cu.astype(np.int32)
        fv, fu = cv - i, cu - j
        k = i * cols + j
        south = h.take(k) * (1 - fu) + h.take(k + 1) * fu
        north = h.take(k + cols) * (1 - fu) + h.take(k + cols + 1) * fu
        z = 0.1 * (south * (1 - fv) + north * fv)
        if self.name == "procedural":
            z = np.where((np.abs(u - cu) < 1) & (np.abs(v - cv) < 1), z, -30.0)
        return z

    def inside(self, x, y):
        return (x >= 0) & (x <= self.size) & (y >= 0) & (y <= self.size)

    def heights(self):
        """The chart's own [cells, cells] of terrain, m."""
        i, j = round(self.y0 / CELL), round(self.x0 / CELL)
        return self.terrain[i:i + self.cells, j:j + self.cells] * 0.1

    def shoalest(self, n):
        """Heights pooled to n x n, keeping the least depth, as a chart does."""
        k, r = divmod(self.cells, n)
        if r:
            raise ValueError(f"{n} must divide {self.cells}")
        return self.heights().reshape(n, k, n, k).max(axis=(1, 3))


@dataclass
class Passage:
    """Where to go, and the safe distance still to run from anywhere (for the reward only)."""
    start: tuple
    goal: tuple
    distance: np.ndarray
    cell: float

    def to_go(self, x, y):
        d, n = self.distance, self.distance.shape[0]
        u, v = np.clip(x / self.cell - 0.5, 0, n - 1.001), np.clip(y / self.cell - 0.5, 0, n - 1.001)
        i, j = int(v), int(u)
        fv, fu = v - i, u - j
        return float((d[i, j] * (1 - fu) + d[i, j + 1] * fu) * (1 - fv)
                     + (d[i + 1, j] * (1 - fu) + d[i + 1, j + 1] * fu) * fv)


def summits(world, count=6, lowest=50.0, apart=700.0):
    """The hilltops a chart would mark, highest first: local maxima at least `apart` metres apart."""
    h, out = world.heights(), []
    left = h.copy()
    left[:4], left[-4:], left[:, :4], left[:, -4:] = 0, 0, 0, 0
    r = round(apart / CELL)
    while len(out) < count and left.max() > lowest:
        i, j = np.unravel_index(left.argmax(), h.shape)
        if h[i, j] >= h[i - 4:i + 5, j - 4:j + 5].max():        # not just the shoulder of a higher hill
            top = float(h[i, j])
            out.append(Mark("summit", f"{top:.0f} m", float((j + 0.5) * CELL), float((i + 0.5) * CELL), top, 25.0, 60.0,
                            (GREEN_HILL,)))
            left[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1] = 0
        else:
            left[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] = 0
    return out


# ---------------------------------------------------------------- the real islands
def _gulf(rng, cells, place):
    terrain, _, meta = gulf.region()
    half, (rows, cols) = cells // 2, terrain.shape
    if place is None:
        i, j = int(rng.integers(half, rows - half)), int(rng.integers(half, cols - half))
        if not gulf.canadian(*gulf.to_latlon(j * CELL, i * CELL)):
            return None
    elif place in gulf.PLACES:
        x, y = gulf.to_xy(*gulf.PLACES[place])
        i, j = int(np.clip(y / CELL, half, rows - half)), int(np.clip(x / CELL, half, cols - half))
    else:
        raise ValueError(f"unknown place {place!r}; choose from {tuple(gulf.PLACES)}")
    world = World("gulf_islands", cells, terrain, (j - half) * CELL, (i - half) * CELL, np.radians(meta["variation_deg"]))
    if place is None and not 0.25 < np.mean(world.heights() < 0) < 0.85:
        return None
    hills = summits(world)
    aids = gulf.marks_in(world.x0, world.y0, world.size, MAX_MARKS - len(hills), rng)
    world.marks = aids + hills
    return world if place or (aids and len(world.marks) >= 3) else None


# ---------------------------------------------------------------- drawn islands
def _spread(rng, candidates, count, spacing, taken):
    """Pick up to `count` cells at random, at least `spacing` metres apart and from `taken`."""
    chosen = []
    for k in rng.permutation(len(candidates)):
        i, j = candidates[k]
        x, y = float((j + 0.5) * CELL), float((i + 0.5) * CELL)
        if all(np.hypot(x - a, y - b) >= spacing for a, b in chosen + taken):
            chosen.append((x, y))
            if len(chosen) == count:
                break
    return chosen


def _procedural(rng, cells, land, lights, towers, buoys, variation_deg):
    n = cells * 3 // 2                                      # crop, so opposite edges do not match
    k = np.hypot(np.fft.fftfreq(n)[None, :], np.fft.fftfreq(n)[:, None])
    amp = (k**2 + (1 / 90) ** 2) ** -1.35                   # filtered noise, cut at the waterline
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * amp).real[:cells, :cells]
    f = (f - f.mean()) / f.std()
    f -= np.quantile(f, 1 - land)
    h = np.where(f > 0, 80 * f, 22 * f)
    world = World("procedural", cells, np.round(h * 10).astype(np.int16),
                  variation=float(np.radians(rng.uniform(-variation_deg, variation_deg))))
    margin = np.zeros_like(h, bool)
    margin[6:-6, 6:-6] = True
    taken = _spread(rng, np.argwhere(grow(h < 0) & (h > 1) & margin), lights, 700, [])
    for n, ((x, y), s) in enumerate(zip(taken, rng.permutation(len(STYLES)))):
        bands, code, colour, period, reach = STYLES[s]
        height = 11.0 if reach >= 12 else 5.5
        world.marks.append(Mark("light", f"Light {'ABCDEFGH'[n]}", x, y, max(float(world.height_at(x, y)), 0) + height,
                                height, 3.5 if reach >= 12 else 2.5, bands, code, colour, float(period), float(reach)))
    if (h > 0).any():
        spots = _spread(rng, np.argwhere((h > np.quantile(h[h > 0], 0.6)) & margin), towers, 500, taken)
        taken = taken + spots
        for n, (x, y) in enumerate(spots):
            world.marks.append(Mark("tower", f"Tower {n + 1}", x, y, float(world.height_at(x, y)) + 25, 25.0, 8.0, (GREY,)))
    gy, gx = np.gradient(h)
    for x, y in _spread(rng, np.argwhere((h < -3) & (h > -6) & margin), buoys, 450, taken):
        i, j = int(y / CELL), int(x / CELL)
        safe = np.degrees(np.arctan2(-gx[i, j], -gy[i, j])) % 360                   # downhill, to deep water
        kind = ("north", "east", "south", "west")[int((safe + 45) // 90) % 4]
        code, period = CARDINAL_LIGHTS[kind]
        world.marks.append(Mark(kind, f"{kind.capitalize()} cardinal", x, y, 4.0, 4.0, 2.0, CARDINAL_BANDS[kind],
                                code, "W", float(period), 3.0))
    for m in world.marks:
        m.phase = float(rng.uniform(0, 60))
    world.marks += summits(world)
    return world if sum(m.kind == "light" for m in world.marks) >= min(lights, 2) else None


# ---------------------------------------------------------------- a passage through it
def _plan(rng, world, length):
    """A departure and a destination joined by a safe route `length` metres long (a range), or None."""
    n = 128
    cell = world.size / n
    free = world.shoalest(n) < -SAFE_DEPTH
    if world.name == "gulf_islands":
        c = (np.arange(n) + 0.5) * cell
        free &= np.array([[gulf.canadian(*gulf.to_latlon(x + world.x0, y + world.y0)) for x in c[::8]]
                          for y in c[::8]]).repeat(8, 0).repeat(8, 1)
    roomy = ~grow(~free, 2)
    edge = int(np.ceil(250 / cell))
    roomy[:edge], roomy[-edge:], roomy[:, :edge], roomy[:, -edge:] = False, False, False, False
    cells = np.argwhere(roomy)
    for _ in range(3 if len(cells) else 0):
        goal = tuple(int(v) for v in cells[rng.integers(len(cells))])
        dist, parent = distance_field(free, goal, cell)
        far = np.argwhere(roomy & (dist >= length[0]) & (dist <= length[1]))
        if len(far):
            i, j = far[rng.integers(len(far))]
            return Passage((float((j + 0.5) * cell), float((i + 0.5) * cell)),
                           ((goal[1] + 0.5) * cell, (goal[0] + 0.5) * cell), fill(dist, parent, cell)[0], cell)
    return None


def make_world(rng, area="gulf_islands", place=None, cells=256, length=(2000.0, 5000.0), land=0.2, lights=4, towers=2,
               buoys=5, variation_deg=20.0):
    """Draw a chart and a passage across it. Returns (World, Passage).

    gulf_islands: `place` names one of `gulf.PLACES`, or None for anywhere in the islands.
    procedural: `land` fraction, the numbers of marks, and `variation_deg` shape the drawn islands.
    """
    if area not in AREAS:
        raise ValueError(f"area must be one of {AREAS}, not {area!r}")
    if cells not in CELLS:
        raise ValueError(f"cells must be one of {CELLS}, not {cells!r}")
    if area == "procedural" and (place is not None or lights > len(STYLES) or lights + towers + buoys > MAX_MARKS - 6):
        raise ValueError(f"procedural charts have no places, at most {len(STYLES)} lights and {MAX_MARKS - 6} marks")
    for _ in range(400):
        world = (_gulf(rng, cells, place) if area == "gulf_islands"
                 else _procedural(rng, cells, land, lights, towers, buoys, variation_deg))
        passage = world and _plan(rng, world, length)
        if passage:
            return world, passage
    raise RuntimeError("no passage found: try a shorter `length` or another place")
