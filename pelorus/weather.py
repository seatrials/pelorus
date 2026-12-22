"""The day: seastate's, as sailrl has it, plus what a boat crossing several miles of islands needs.

A "squall" or a 12 m/s "random" day means the same here as in sailrl: both use `seastate.Day`. This module
adds wind from any direction, puffs that keep up with the boat, and the lee of the land.

Axes and angles are seastate's here: x east, y north, directions counter-clockwise from east, wind
directions "from", wave and current directions "towards".
"""

import math

import numpy as np
from seastate import PRESETS, Conditions, Day, make_conditions, make_current
from seastate.waves import wind_sea
from seastate.wind import AnalyticalWind

_FETCH = np.concatenate([np.arange(40, 1000, 40.0), np.geomspace(1000, 20000, 60)])


class BoatWind(AnalyticalWind):
    """seastate's puffs, shifts and fronts, from any direction, in a patch that travels with the boat."""

    def __init__(self, speed=5.0, direction=None, **kw):
        self._speed, self._from = speed, direction
        super().__init__(**kw)

    def reset(self, rng):
        super().reset(rng)
        self.base_speed = float(self._speed)
        self.base_direction = float(rng.uniform(-math.pi, math.pi) if self._from is None else self._from)
        for i in range(self.n_puffs):
            self._spawn(i, anywhere=True)

    def follow(self, x, y):
        """Move the patch. Puffs left behind come back in on the far side; fronts stay where they are."""
        new = np.array([x, y], float)
        for f in self.fronts:
            f["pos"] -= float((new - self.center) @ f["normal"])
        self.center = new
        dw = self._downwind()                               # wrap within the area seastate keeps them in, so
        axes = np.array([dw, [-dw[1], dw[0]]])              # there are as many puffs about as on a race course
        half = np.array([self.area_radius + 100, self.area_radius])
        off = (self.puff_xy - new) @ axes.T
        self.puff_xy = new + ((off + half) % (2 * half) - half) @ axes


def wind_for(storminess, rng):
    """A mean wind that suits a named day: 2-8 m/s when settled, 10-14 m/s in a squall."""
    return float(rng.uniform(2 + 8 * storminess, 8 + 6 * storminess))


class Weather(Day):
    """One episode's weather. `weather` is any of seastate's presets, `"random"`, or a `Conditions`."""

    def __init__(self, weather="random", wind_speed=None, wind_from=None, current=None, drift=True):
        super().__init__(BoatWind(), "spectral", weather=weather)
        self.wind_speed, self.wind_from = wind_speed, wind_from
        self.current_spec, self.drift = current, drift

    def reset(self, rng, world, x, y):
        self.world, speed = world, self.wind_speed
        if speed is None:
            speed = (float(rng.uniform(2, 12)) if self.weather == "random"
                     else wind_for(make_conditions(self.weather).storminess, rng))
        self.wind = BoatWind(speed, self.wind_from, center=(x, y))
        if self.current_spec == "tidal":                    # a stream that suits open water
            self.current = make_current("tidal", max_speed=float(rng.uniform(0.2, 1.0)))
        else:
            self.current = make_current(self.current_spec)
        super().reset(rng)
        self._shelter(x, y)

    def step(self, dt, x, y):
        """The control step: the wind's patch follows the boat, the day drifts, and the land gives a lee."""
        self.wind.follow(x, y)
        if self.drift:
            super().step(dt)
        self._shelter(x, y)

    def _shelter(self, x, y):
        """How much of the open sea gets here: 1 in the open, less in the lee of the land."""
        d = self.wind.base_direction + np.radians([-30, -15, 0, 15, 30])
        h = self.world.height_at(x + _FETCH[:, None] * np.cos(d), y + _FETCH[:, None] * np.sin(d))
        dry = h > 0
        reach = np.where(dry.any(axis=0), _FETCH[dry.argmax(axis=0)], np.inf).clip(max=self.waves.fetch)
        full = wind_sea(self.wind.base_speed, self.waves.fetch)[0]
        self.shelter = float(np.mean([wind_sea(self.wind.base_speed, f)[0] for f in reach]) / max(full, 1e-6))

    # ------------------------------------------------------------------ what the boat feels
    def current_at(self, x, y):
        u, v = self.current.velocity(x, y)
        return float(u), float(v)

    @property
    def wave_height(self):
        """Significant height at the boat, m, after the lee and the rain."""
        a = self.waves.components.amplitude
        return float(4 * np.sqrt(np.sum(a * a) / 2)) * self.shelter

    def tilt(self, length):
        """RMS slope of the sea under a hull this long, which averages out the waves shorter than itself."""
        c = self.waves.components
        slope = c.amplitude * c.k * np.sinc(c.k * length / (2 * np.pi))
        return float(np.sqrt(np.sum(slope**2) / 2)) * self.shelter

    def sea_at(self, x, y):
        """(elevation, slope east, slope north) of the water at the boat."""
        s = self.waves.sample(x, y)
        return tuple(float(v) * self.shelter for v in (s.eta, s.slope_x, s.slope_y))

    def describe(self):
        knots = self.wind.base_speed / 0.5144
        point = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[
            round(((90 - math.degrees(self.wind.base_direction)) % 360) / 45) % 8]
        return f"{self.conditions.describe()}, wind {point} {knots:.0f} kn, sea {self.wave_height:.1f} m"


__all__ = ["PRESETS", "Conditions", "Weather"]
