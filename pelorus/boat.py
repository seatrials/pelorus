"""The boat: any powered boat in onedesign, pushed about by wind, sea and stream.

Every number about the boat itself comes from onedesign (`onedesign.spec`), which says where each one
was published or that it is an estimate. This module only turns them into motion.

The agent knows its throttle, and the boat's speed table says what that gives in calm water. What it
really makes good depends on its bottom, the sea, the wind and the stream, and nothing reports it.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from onedesign import spec

AIR, WATER = 1.225, 1025.0              # kg/m3
CD_AIR, CD_WATER = 1.0, 1.2             # broadside drag of the topsides and of the underwater body
LIFT_SLOPE = 1.5                        # per rad, side force of a low, long underwater body
SLEW = 0.15                             # rad/s per unit of sea slope across the boat


@dataclass(frozen=True)
class Particulars:
    """What pelorus needs to know about a boat, SI units."""
    id: str
    name: str
    length: float
    draft: float                        # under way
    eye: float                          # helmsman's eye above the water
    rpm: tuple                          # the speed table: rpm ...
    speeds: tuple                       # ... and speed through calm water
    lag: float                          # s, of speed behind throttle
    turn_radius: float
    turn_acceleration: float            # m/s2, what limits a turn at speed
    wheel_time: float                   # s, amidships to hard over
    sea_loss: float                     # share of speed per metre of head sea
    area_above: float
    area_below: float

    @property
    def top_speed(self):
        return self.speeds[-1]

    def table_speed(self, throttle):
        """The speed table: calm-water speed at a throttle setting, 0 (neutral) to 1 (highest rpm)."""
        return float(np.interp(throttle * self.rpm[-1], self.rpm, self.speeds))

    def throttle_for(self, speed):
        """The throttle setting that should give a speed in calm water."""
        return float(np.interp(speed, self.speeds, self.rpm) / self.rpm[-1])


@lru_cache(maxsize=None)
def particulars(boat="outrage280"):
    """Read a boat from onedesign."""
    b = spec.load(boat)
    if "performance.speed_at_rpm" not in b.quantities:
        raise ValueError(f"{b.name} has no engine in onedesign; pelorus needs a powered boat")
    rpm, speeds = zip(*b.q("performance.speed_at_rpm"))
    draft = "hull.draft_engines_down" if "hull.draft_engines_down" in b.quantities else "hull.draft"
    return Particulars(
        b.id, b.name, b.q("hull.loa"), b.q(draft), b.q("helm.eye_height"), (0.0, *map(float, rpm)),
        (0.0, *map(float, speeds)), b.q("handling.speed_time_constant"), b.q("handling.turn_radius"),
        b.q("handling.turn_acceleration"), b.q("handling.wheel_time"), b.q("handling.sea_speed_loss"),
        b.q("hull.lateral_area_above"), b.q("hull.lateral_area_below"))


@dataclass
class Boat:
    x: float
    y: float
    heading: float                      # rad, true, clockwise from north
    model: Particulars = field(default_factory=particulars)
    speed_factor: float = 1.0           # real speed over the speed table's, in calm water
    speed: float = 0.0                  # m/s through the water, along the heading
    wheel: float = 0.0                  # -1 full port, +1 full starboard
    throttle: float = 0.0
    over_ground: tuple = (0.0, 0.0)     # m/s, east and north

    def leeway(self, wind, current=(0.0, 0.0)):
        """Sideways drift through the water, m/s, + to starboard: the wind's push on the topsides against
        the drag and (under way) the lift of the underwater body."""
        c, s = np.cos(self.heading), np.sin(self.heading)
        beam = (wind[0] - current[0]) * c - (wind[1] - current[1]) * s
        push = AIR * CD_AIR * self.model.area_above * beam * beam
        a, b = WATER * CD_WATER * self.model.area_below, WATER * LIFT_SLOPE * self.model.area_below * self.speed
        return float(np.sign(beam) * (np.sqrt(b * b + 4 * a * push) - b) / (2 * a))

    def step(self, wheel, throttle, dt, current=(0.0, 0.0), wind=(0.0, 0.0), wave_height=0.0, waves_to=0.0,
             slope=(0.0, 0.0)):
        """`waves_to` is the true bearing the waves run towards; `slope` the sea's slope, east and north."""
        m = self.model
        self.throttle = float(np.clip(throttle, 0, 1))
        travel = dt / m.wheel_time
        self.wheel += float(np.clip(np.clip(wheel, -1, 1) - self.wheel, -travel, travel))
        head_on = 0.5 * (1 - np.cos(self.heading - waves_to))                       # 1 = into the sea
        loss = min(0.7, m.sea_loss * wave_height * (0.25 + 0.75 * head_on))
        target = m.table_speed(self.throttle) * self.speed_factor * (1 - loss)
        self.speed += (target - self.speed) * (1 - np.exp(-dt / m.lag))
        rate = min(self.speed / m.turn_radius, m.turn_acceleration / max(self.speed, 0.1))
        s, c = np.sin(self.heading), np.cos(self.heading)
        across = slope[0] * c - slope[1] * s                                        # + = higher to starboard
        turn = rate * self.wheel - SLEW * float(np.clip(across, -0.3, 0.3))
        mid = self.heading + 0.5 * turn * dt
        s, c, side = np.sin(mid), np.cos(mid), self.leeway(wind, current)
        u = self.speed * s + side * c + current[0]
        v = self.speed * c - side * s + current[1]
        self.x += float(u * dt)
        self.y += float(v * dt)
        self.over_ground = (float(u), float(v))
        self.heading = float((self.heading + turn * dt) % (2 * np.pi))
