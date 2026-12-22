"""The Gymnasium environment: take the boat from departure to destination by eye."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import view
from .boat import Boat, particulars
from .chart import MARK_FIELDS, draw_chart, mark_table
from .gulf import TidalStream
from .weather import Weather
from .world import CELLS, MAX_MARKS, make_world

SUBSTEP = 0.5                           # s, the longest step of the physics
LOOK_RATE = np.radians(60)              # rad/s, how fast the pelorus turns
OBS_MODES = ("pixels", "sightings", "both")


def _pair(a):
    return np.array([np.sin(a), np.cos(a)], np.float32)


class PelorusEnv(gym.Env):
    """Coastal navigation with a stopwatch, a compass and a chart.

    Action, Box(-1, 1, (4,)):
        0 wheel       -1 full port, +1 full starboard
        1 throttle    -1 neutral, +1 highest rpm; in between, rpm in proportion
        2 look        turns the pelorus (where the eye points), +1 = 60 deg/s to starboard
        3 stopwatch   rising above 0 zeroes the stopwatch; it then runs on

    Observation, a Dict with the instruments, the chart and the view:
        compass       (sin, cos) of the compass heading: magnetic, with deviation, and it swings
        stopwatch     seconds since it was last zeroed
        pelorus       (sin, cos) of the relative bearing the eye points along
        controls      where the wheel (-1..1) and the throttle (0..1) actually are
        chart         north-up picture of the chart, uint8
        chart_marks   the labels printed on it, one row per mark (`chart.MARK_FIELDS`)
        chart_notes   (sin, cos) of the variation, the chart's width in km, then the departure and the
                      destination as fractions of the chart (departure -1, -1 when it is not charted)
        view          "pixels", "both": the view along the pelorus, uint8
        sightings     "sightings", "both": per charted mark (seen, sin, cos) of its relative bearing

    There is no position, speed, depth, wind or current anywhere in the observation. The throttle
    is known; what it gives over the ground has to be worked out. `info["truth"]` holds
    the hidden values for evaluation; an agent that reads it is cheating.

    The place: `area="gulf_islands"` (real charts, `place=` for one of `gulf.PLACES`) or `"procedural"`
    (new islands every episode). More in `world=dict(...)`, see `world.make_world`.

    The day: `weather` is `"random"` or any seastate preset (clear, morning, golden, dusk, night, hazy,
    overcast, fog, rain, squall) or `Conditions`; `wind_speed` (m/s) and `wind_from` (true bearing,
    degrees) fix the wind. `current` is "auto" (the modelled tidal stream, or a drawn one for procedural
    charts), None, or any seastate current; `current_scale` multiplies the modelled stream.

    The boat: `boat` is the id of any powered boat in onedesign.

    At night use a shorter dt: with 1 s steps a quick light (one flash a second) looks steady; 0.25 shows it.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(self, render_mode=None, area="gulf_islands", place=None, weather="random", boat="outrage280",
                 obs_mode="pixels", view_size=(64, 256), fov_deg=90.0, chart_px=128, dt=1.0, max_time=1800.0,
                 wind_speed=None, wind_from=None, current="auto", current_scale=1.0, weather_drift=True, speed_error=0.06,
                 deviation_deg=3.0, compass_noise_deg=1.0, sight_noise_deg=0.5, charted_departure=True,
                 arrival_radius=100.0, reward="progress", chart_seed=None, world=None):
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, not {obs_mode!r}")
        if reward not in ("progress", "sparse"):
            raise ValueError(f"reward must be 'progress' or 'sparse', not {reward!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unknown render_mode {render_mode!r}")
        self.world_kwargs = dict(world or {}, area=area, place=place)
        cells = self.world_kwargs.get("cells", CELLS[0])
        if cells % chart_px:
            raise ValueError(f"chart_px must divide {cells}")
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.render_mode, self.obs_mode, self.reward_mode = render_mode, obs_mode, reward
        self.view_size, self.fov, self.chart_px = tuple(view_size), float(np.radians(fov_deg)), chart_px
        self.dt, self.max_time = float(dt), float(max_time)
        self.current, self.current_scale = current, current_scale
        wind_dir = None if wind_from is None else np.radians(90 - wind_from)        # seastate's angles
        self.weather = Weather(weather, wind_speed, wind_dir, None, weather_drift)
        self.model = particulars(boat)
        self.speed_error, self.deviation = speed_error, np.radians(deviation_deg)
        self.compass_noise, self.sight_noise = np.radians(compass_noise_deg), np.radians(sight_noise_deg)
        self.charted_departure, self.arrival_radius = charted_departure, arrival_radius
        self.chart_seed = chart_seed
        self._fixed = None
        self._bridge = None

        inf = np.inf
        obs = {
            "compass": spaces.Box(-1, 1, (2,), np.float32),
            "stopwatch": spaces.Box(0, inf, (1,), np.float32),
            "pelorus": spaces.Box(-1, 1, (2,), np.float32),
            "controls": spaces.Box(-1, 1, (2,), np.float32),
            "chart": spaces.Box(0, 255, (chart_px, chart_px, 3), np.uint8),
            "chart_marks": spaces.Box(0, inf, (MAX_MARKS, len(MARK_FIELDS)), np.float32),
            "chart_notes": spaces.Box(-1, inf, (7,), np.float32),
        }
        if obs_mode != "sightings":
            obs["view"] = spaces.Box(0, 255, (*self.view_size, 3), np.uint8)
        if obs_mode != "pixels":
            obs["sightings"] = spaces.Box(-1, 1, (MAX_MARKS, 3), np.float32)
        self.observation_space = spaces.Dict(obs)
        self.action_space = spaces.Box(-1, 1, (4,), np.float32)

    # ------------------------------------------------------------------ episode

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.chart_seed is None:
            self.world, self.passage = make_world(rng, **self.world_kwargs)
        else:                                               # one chart for every episode
            if self._fixed is None:
                self._fixed = make_world(np.random.default_rng(self.chart_seed), **self.world_kwargs)
            self.world, self.passage = self._fixed
        current = self.current
        if isinstance(current, str) and current == "auto":
            current = (TidalStream(self.world.x0, self.world.y0, self.current_scale)
                       if self.world.name == "gulf_islands" else "tidal")
        self.weather.current_spec = current
        self.weather.reset(rng, self.world, *self.passage.start)
        self.boat = Boat(*self.passage.start, heading=float(rng.uniform(0, 2 * np.pi)), model=self.model,
                         speed_factor=float(1 + rng.uniform(-self.speed_error, self.speed_error)))
        self._deviation = (rng.uniform(0, self.deviation), rng.uniform(0, 2 * np.pi))
        self._swing = 0.0                                   # rad, the compass card's error of the moment
        self._feel_the_sea()
        self.t = 0.0
        self.pelorus = 0.0                                  # rad, relative to the bow
        self.stopwatch = 0.0
        self._pressed = False
        self.track = [(self.boat.x, self.boat.y)]
        self._route = max(self.passage.to_go(self.boat.x, self.boat.y), 1.0)
        self._to_go = self._route
        self._chart = draw_chart(self.world, self.passage, self.chart_px, self.charted_departure)
        self._marks = mark_table(self.world)
        start = [v / self.world.size for v in self.passage.start] if self.charted_departure else [-1, -1]
        self._notes = np.array([np.sin(self.world.variation), np.cos(self.world.variation), self.world.size / 1000,
                                *start, *(v / self.world.size for v in self.passage.goal)], np.float32)
        if self._bridge is not None:
            self._bridge.new_chart()
        self._obs = self._observe()
        if self.render_mode == "human":
            self.render()
        return self._obs, self._info("under way")

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("the action must be four finite numbers")
        self.pelorus = float(view.wrap(self.pelorus + action[2] * LOOK_RATE * self.dt))
        pressed = action[3] > 0
        if pressed and not self._pressed:
            self.stopwatch = 0.0
        self._pressed = bool(pressed)

        outcome = "under way"
        n = int(np.ceil(self.dt / SUBSTEP - 1e-9))
        h = self.dt / n
        for _ in range(n):
            b, w = self.boat, self.weather
            b.step(action[0], (action[1] + 1) / 2, h, w.current_at(b.x, b.y), w.wind_at(b.x, b.y), w.wave_height,
                   -np.pi / 2 - w.wind.base_direction, self._sea[1:])       # waves run downwind
            w.advance(h)
            self._feel_the_sea()
            self.t += h
            self.stopwatch += h
            outcome = self._outcome()
            if outcome != "under way":
                break
        self.weather.step(self.dt, self.boat.x, self.boat.y)
        self.track.append((self.boat.x, self.boat.y))
        terminated = outcome != "under way"
        truncated = not terminated and self.t >= self.max_time
        if truncated:
            outcome = "out of time"

        to_go = self.passage.to_go(self.boat.x, self.boat.y)
        reward = {"arrived": 10.0, "aground": -10.0, "off the chart": -10.0}.get(outcome, 0.0)
        if self.reward_mode == "progress":
            reward += 10.0 * (self._to_go - to_go) / self._route - 0.002 * self.dt
        self._to_go = to_go
        self._obs = self._observe()
        if self.render_mode == "human":
            self.render()
        return self._obs, float(reward), terminated, truncated, self._info(outcome)

    def _outcome(self):
        b = self.boat
        if not self.world.inside(b.x, b.y):
            return "off the chart"
        if self.world.height_at(b.x, b.y) > -self.model.draft:
            return "aground"
        if np.hypot(b.x - self.passage.goal[0], b.y - self.passage.goal[1]) < self.arrival_radius:
            return "arrived"
        return "under way"

    # ------------------------------------------------------------------ senses

    def _feel_the_sea(self):
        """The hull rides the waves: heave, and half the slope of the water under it."""
        heave, east, north = self.weather.sea_at(self.boat.x, self.boat.y)
        self._sea = (heave, float(np.clip(0.5 * east, -0.2, 0.2)), float(np.clip(0.5 * north, -0.2, 0.2)))

    def _observe(self):
        b, rng = self.boat, self.np_random
        size, phase = self._deviation
        deviation = size * np.sin(b.heading + phase)
        motion = self.weather.tilt(self.model.length)       # a seaway makes the card swing and the eye unsteady
        keep = np.exp(-self.dt / 2.0)
        spread = self.compass_noise + np.radians(100) * motion
        self._swing = self._swing * keep + spread * np.sqrt(1 - keep**2) * rng.normal()
        compass = b.heading - self.world.variation - deviation + self._swing
        self.compass = float(compass % (2 * np.pi))
        obs = {
            "compass": _pair(compass),
            "stopwatch": np.array([self.stopwatch], np.float32),
            "pelorus": _pair(self.pelorus),
            "controls": np.array([b.wheel, b.throttle], np.float32),
            "chart": self._chart.copy(),
            "chart_marks": self._marks.copy(),
            "chart_notes": self._notes.copy(),
        }
        look = b.heading + self.pelorus
        if self.obs_mode != "sightings":
            obs["view"] = self.look(look)
        if self.obs_mode != "pixels":
            seen, bearing = view.sight(self.world, b.x, b.y, look, self.weather, self.t, self.dt, self.fov,
                                       self.model.eye)
            blunt = np.array([3.0 if m.kind == "summit" else 1.0 for m in self.world.marks])     # hilltops are broad
            rel = bearing - b.heading + rng.normal(0, 1, len(seen)) * (self.sight_noise * blunt + np.radians(40) * motion)
            table = np.zeros((MAX_MARKS, 3), np.float32)
            table[:len(seen)] = np.stack([np.ones(len(seen)), np.sin(rel), np.cos(rel)], 1) * seen[:, None]
            obs["sightings"] = table
        return obs

    def look(self, bearing, size=None, fov=None):
        """The view from the boat along a true bearing."""
        return view.render(self.world, self.boat.x, self.boat.y, bearing, self.weather, self.t, self.dt,
                           size or self.view_size, fov or self.fov, self._sea, self.boat.over_ground, self.model.eye)

    def _info(self, outcome):
        b, goal = self.boat, self.passage.goal
        return {"outcome": outcome, "is_success": outcome == "arrived", "truth": {
            "time": self.t, "position": (float(b.x), float(b.y)), "heading": b.heading, "speed": float(b.speed),
            "over_ground": b.over_ground, "speed_factor": b.speed_factor,
            "current": self.weather.current_at(b.x, b.y),
            "wind": tuple(float(v) for v in self.weather.wind_at(b.x, b.y)),
            "wave_height": self.weather.wave_height, "visibility": self.weather.conditions.visibility,
            "weather": self.weather.describe(),
            "distance_to_go": self._to_go, "route_length": self._route,
            "range_to_destination": float(np.hypot(b.x - goal[0], b.y - goal[1]))}}

    # ------------------------------------------------------------------ display

    def render(self):
        """The bridge: view, chart and instruments, with the true track, which the agent never sees."""
        if self.render_mode is None:
            return None
        if self._bridge is None:
            from .bridge import Bridge
            self._bridge = Bridge(self)
        frame = self._bridge.draw(truth=True)
        if self.render_mode == "human":
            self._bridge.show(frame, self.metadata["render_fps"])
            return None
        return frame

    def close(self):
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
