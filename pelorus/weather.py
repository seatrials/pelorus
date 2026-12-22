"""The day: sailrl's weather, wind, sea and current, coupled the way sailrl's `RaceSim` couples them.

The models themselves are sailrl's own (`pelorus.sailrl_world`), so a "squall" or a 12 m/s "random" day
means the same in both. This module adds only what a boat crossing several miles of islands needs:
wind from any direction, puffs that keep up with the boat, and the lee of the land.

Axes and angles are sailrl's here: x east, y north, directions counter-clockwise from east, wind
directions "from", wave and current directions "towards".
"""

import copy
import math

import numpy as np

from .sailrl_world.current import CurrentModel, make_current
from .sailrl_world.waves import make_waves, wind_sea
from .sailrl_world.weather import PRESETS, Conditions, WeatherProcess, make_conditions, sample_conditions, sea_state_for
from .sailrl_world.wind import AnalyticalWind

NIGHTFALL = -6.0                    # deg, WeatherProcess never lets the sun sink below this
_FETCH = np.concatenate([np.arange(40, 1000, 40.0), np.geomspace(1000, 20000, 60)])


class BoatWind(AnalyticalWind):
    """sailrl's puffs, shifts and fronts, from any direction, in a patch that travels with the boat."""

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
        dw = self._downwind()                               # wrap within the area sailrl keeps them in, so
        axes = np.array([dw, [-dw[1], dw[0]]])              # there are as many puffs about as on a race course
        half = np.array([self.area_radius + 100, self.area_radius])
        off = (self.puff_xy - new) @ axes.T
        self.puff_xy = new + ((off + half) % (2 * half) - half) @ axes


def wind_for(storminess, rng):
    """A mean wind that suits a named day: 2-8 m/s when settled, 10-14 m/s in a squall."""
    return float(rng.uniform(2 + 8 * storminess, 8 + 6 * storminess))


class Weather:
    """One episode's weather. `weather` is any sailrl preset, `"random"`, or a `Conditions`."""

    def __init__(self, weather="random", wind_speed=None, wind_from=None, current=None, drift=True):
        if isinstance(weather, str) and weather != "random" and weather not in PRESETS:
            raise ValueError(f"unknown weather {weather!r}; choose from {(*PRESETS, 'random')}")
        self.spec, self.wind_speed, self.wind_from = weather, wind_speed, wind_from
        self.current_spec, self.drift = current, drift

    def reset(self, rng, world, x, y):
        self.world = world
        # its own stream, seeded from (not drawn from) the episode's, as RaceSim does
        wrng = np.random.default_rng([int(copy.deepcopy(rng).integers(2**62)), 0xC10D])
        named = None if self.spec == "random" else make_conditions(self.spec)
        speed = self.wind_speed
        if speed is None:
            speed = float(rng.uniform(2, 12)) if named is None else wind_for(named.storminess, rng)
        self.wind = BoatWind(speed, self.wind_from, center=(x, y))
        self.wind.reset(rng)
        self.conditions = named or sample_conditions(wrng, wind_speed=speed)
        self.waves = make_waves("spectral")
        if named is None:
            sea = sea_state_for(self.conditions.storminess, wrng)
            self.waves.fetch = sea["fetch"]
            if sea["swell_hs"] > 0:
                self.waves.swell_hs, self.waves.swell_tp = sea["swell_hs"], sea["swell_tp"]
                self.waves.swell_direction = self.wind.base_direction + math.pi + sea["swell_offset"]
        self.waves.reset(rng, self.wind)
        self.process = WeatherProcess(self.conditions, wrng)
        self.waves.set_rain(self.conditions.rain)
        if self.conditions.storminess > 0.5:
            self.wind.puff_a = self.wind.puff_a * (1.0 + 0.35 * (self.conditions.storminess - 0.5))
        spec = self.current_spec
        if spec == "tidal":                                 # a stream that suits open water
            spec = make_current("tidal", max_speed=float(rng.uniform(0.2, 1.0)))
        self.current: CurrentModel = make_current(spec)
        self.current.reset(rng, self.wind)
        self._shelter(x, y)

    def advance(self, dt):
        """The physics step: air and water move."""
        self.wind.advance(dt)
        self.waves.advance(dt)
        self.current.advance(dt)

    def step(self, dt, x, y):
        """The control step: the day drifts, showers bring rain, gusts and shifts (sailrl issue 32)."""
        self.wind.follow(x, y)
        if self.drift:
            base, sp, fr = self.process.base, self.wind.base_speed, self.wind.base_direction
            self.conditions = self.process.step(dt, (-sp * math.cos(fr), -sp * math.sin(fr)))
            if base.sun_elevation < NIGHTFALL:              # the drift would turn night into dusk
                self.conditions = self.conditions.replace(sun_elevation=base.sun_elevation)
            self.waves.set_rain(self.conditions.rain)
            if self.process.squall_just_started:
                self.wind.add_gust_front(strength=0.45 * self.process.shower_peak,
                                         veer_deg=math.degrees(self.process.squall_shift_rad))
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
    def wind_at(self, x, y):
        """Air velocity (east, north), m/s."""
        u, v = self.wind.velocity(x, y)
        k, a = self.process.wind_gust_factor, self.process.wind_shift_rad
        c, s = math.cos(a), math.sin(a)
        return (u * c - v * s) * k, (u * s + v * c) * k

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
