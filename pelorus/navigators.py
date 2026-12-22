"""Baseline navigators. They use the observation and the boat's published particulars, nothing else.

`DeadReckoner` plots a course on the chart and runs it on compass, throttle and stopwatch, never
looking out. `Pilot` does the same and corrects its position, the stream and its own compass and speed
errors with bearings of charted marks. It needs `obs_mode="sightings"` or `"both"`.
"""

import numpy as np

from .boat import particulars
from .chart import DEEP, LAND, MARK_FIELDS, SHALLOW, SHOAL
from .routing import distance_field, fill, grow

_SUMMIT = MARK_FIELDS.index("is_summit")


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _is(chart, tint):
    return (chart == np.array(tint, np.uint8)).all(axis=-1)


class DeadReckoner:
    look = False

    def __init__(self, boat="outrage280", cruise=10.0):
        self.boat, self.cruise = particulars(boat), cruise

    def reset(self, obs):
        """Lay the course: read the chart's tints and find the way through safe water."""
        chart, notes = obs["chart"][::-1], obs["chart_notes"]               # row 0 = south
        if notes[3] < 0:
            raise ValueError("these navigators need a charted departure")
        n, self.size = chart.shape[0], 1000.0 * float(notes[2])
        self.cell = self.size / n
        self.variation = float(np.arctan2(notes[0], notes[1]))
        start, self.goal = notes[3:5] * self.size, notes[5:7] * self.size
        danger = _is(chart, LAND) | _is(chart, SHOAL)
        free = _is(chart, DEEP) | _is(chart, SHALLOW)
        rows, cols = np.indices((n, n))
        for p in (start, self.goal):                                        # the symbols hide safe water
            i, j = self._cell(p, n)
            free |= (np.hypot(rows - i, cols - j) < n / 25) & ~danger
        near = sum(w * grow(~free, k).astype(float) for k, w in ((1, 6.0), (2, 3.0), (4, 1.0)))
        dist, parent = distance_field(free, self._cell(self.goal, n), self.cell, 1.0 + near)
        self.next = fill(dist, parent, self.cell)[1]
        self.n = n
        self.marks = obs["chart_marks"]
        # position east and north, stream east and north, compass error, speed factor
        self.state = np.array([start[0], start[1], 0, 0, 0, 1.0], float)
        self.cov = np.diag([15.0, 15.0, 0.5, 0.5, np.radians(3), 0.05]) ** 2
        self.speed, self.clock = 0.0, float(obs["stopwatch"][0])
        self.search = 0.0
        return self

    def _cell(self, p, n=None):
        n = n or self.n
        return tuple(int(v) for v in np.clip([p[1] / self.cell, p[0] / self.cell], 0, n - 1))

    def act(self, obs):
        compass = float(np.arctan2(obs["compass"][0], obs["compass"][1]))
        now = float(obs["stopwatch"][0])
        self._reckon(compass, float(obs["controls"][1]), now - self.clock)
        self.clock = now
        if self.look:
            self._take_bearings(compass, obs["sightings"])
        x, y, cx, cy, error, _ = self.state
        heading = compass + self.variation + error
        ahead = self._aim(np.array([x, y]))
        track = np.arctan2(ahead[0] - x, ahead[1] - y)
        across = cx * np.cos(track) - cy * np.sin(track)                    # the stream, + to starboard of the track
        course = track - np.arcsin(np.clip(across / max(self.speed, 3.0), -0.7, 0.7))
        off = _wrap(course - heading)
        rate = min(max(self.speed, 1.0) / self.boat.turn_radius, self.boat.turn_acceleration / max(self.speed, 1.0))
        slow = abs(off) > 0.6 or np.hypot(*(self.goal - self.state[:2])) < 200
        throttle = self.boat.throttle_for(0.5 * self.cruise if slow else self.cruise)
        return np.array([np.clip(off / (3 * rate), -1, 1), 2 * throttle - 1, 0.75 if self.look else 0.0, -1.0], np.float32)

    def _reckon(self, compass, throttle, dt):
        """Run on the position by compass, speed table and stopwatch."""
        x, y, cx, cy, error, factor = self.state
        self.speed += (self.boat.table_speed(throttle) * factor - self.speed) * (1 - np.exp(-dt / self.boat.lag))
        h = compass + self.variation + error
        ds = self.speed * dt
        self.state[:2] += ds * np.sin(h) + cx * dt, ds * np.cos(h) + cy * dt
        F = np.eye(6)
        F[0, 2] = F[1, 3] = dt
        F[0, 4], F[1, 4] = ds * np.cos(h), -ds * np.sin(h)
        F[0, 5], F[1, 5] = ds * np.sin(h) / factor, ds * np.cos(h) / factor
        self.cov = F @ self.cov @ F.T + np.diag([0.3, 0.3, 1e-5, 1e-5, 1e-8, 1e-7]) * dt

    def _take_bearings(self, compass, sightings):
        """Correct the plot with every mark in sight (an extended Kalman filter)."""
        for mark, (seen, s, c) in zip(self.marks, sightings):
            if not seen:
                continue
            dx, dy = mark[1] * self.size - self.state[0], mark[2] * self.size - self.state[1]
            r2 = dx * dx + dy * dy
            if r2 < 50**2:
                continue
            H = np.array([-dy / r2, dx / r2, 0, 0, -1, 0])
            off = _wrap(compass + self.variation + np.arctan2(s, c) - (np.arctan2(dx, dy) - self.state[4]))
            var = H @ self.cov @ H + np.radians(5 if mark[_SUMMIT] else 3) ** 2
            if off * off > 16 * var:
                continue
            gain = self.cov @ H / var
            self.state += gain * off
            self.cov -= np.outer(gain, H @ self.cov)
            self.state[5] = np.clip(self.state[5], 0.6, 1.3)

    def _aim(self, here):
        """A point on the route some way ahead; once there, an opening spiral round the destination."""
        if self.search or np.hypot(*(self.goal - here)) < 50:
            self.search += 1.0
            turn = 0.45 * np.sqrt(self.search)
            return np.clip(self.goal + (60 + 15 * turn) * np.array([np.sin(turn), np.cos(turn)]), 50, self.size - 50)
        i, j = self._cell(here)
        k = i * self.n + j
        for _ in range(max(3, round(12 * max(self.speed, 5.0) / self.cell))):
            k = self.next.flat[k]
        i, j = divmod(int(k), self.n)
        point = np.array([(j + 0.5) * self.cell, (i + 0.5) * self.cell])
        return self.goal if np.hypot(*(self.goal - point)) < self.cell else point


class Pilot(DeadReckoner):
    look = True


NAVIGATORS = {"dead_reckoner": DeadReckoner, "pilot": Pilot}
