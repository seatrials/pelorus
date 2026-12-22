"""Marks: lights, towers, summits and buoys that the chart names and the eye can find (IALA region B)."""

import re
from dataclasses import dataclass

NMI = 1852.0
KINDS = ("light", "tower", "summit", "port", "starboard", "junction", "north", "east", "south", "west", "special")
BUOYS = KINDS[3:]
WHITE, RED, GREEN = (245, 245, 240), (205, 40, 35), (25, 135, 65)
BLACK, YELLOW, GREY = (25, 25, 28), (245, 205, 30), (125, 118, 112)
GREEN_HILL = (60, 85, 60)
LIGHTS = {"W": (255, 250, 225), "R": (255, 50, 40), "G": (60, 255, 120), "Y": (255, 205, 60)}
CARDINAL_BANDS = {"north": (BLACK, YELLOW), "south": (YELLOW, BLACK),       # top to bottom
                  "east": (BLACK, YELLOW, BLACK), "west": (YELLOW, BLACK, YELLOW)}


def rhythm(code, period):
    """When a light shows within its period: (period, [(start, length), ...]), seconds.

    The flash lengths are typical ones; the List of Lights gives them for a few lights only."""
    if not code:
        return 1.0, []
    if code == "F":
        return 1.0, [(0.0, 1.0)]
    n = [int(k) for k in re.findall(r"\d+", code)] or [1]
    if code.startswith("VQ"):
        return (period or 0.5, [(0.5 * i, 0.25) for i in range(n[0])])
    if code.startswith("Q"):
        return (period or 1.0, [(1.0 * i, 0.3) for i in range(n[0])])
    period = period or 4.0
    if code == "Iso":
        return period, [(0.0, period / 2)]
    if len(n) == 2:                                         # composite: 2 + 1
        return period, [(0.0, 0.3), (0.7, 0.3), (2.2, 0.3)]
    gap = min(2.5, period / (n[0] + 1))
    return period, [(gap * i, 0.5) for i in range(n[0])]


@dataclass
class Mark:
    kind: str
    name: str
    x: float
    y: float
    top: float                      # m, height of its top above the water
    height: float                   # m, of the structure itself
    width: float
    bands: tuple                    # colours, top to bottom
    code: str = ""                  # "Fl", "Q", "Fl(2+1)", ...; "" = unlit
    colour: str = "W"
    period: float = 0.0
    range: float = 0.0              # nominal range, nautical miles
    phase: float = 0.0              # s, not on the chart

    def lit(self, t, dt=0.0):
        """Whether the light shows at any moment of (t - dt, t]."""
        period, flashes = rhythm(self.code, self.period)
        s = (t + self.phase) % period
        return any((s - a) % period < length + dt for a, length in flashes)

    def characteristic(self):
        if not self.code:
            return ""
        colour = "" if self.colour == "W" else " " + self.colour
        period = f" {self.period:g}s" if self.period and self.code not in ("F", "Q", "VQ") else ""
        return f"{self.code}{colour}{period}"


def look_of(name, description, focal, reach):
    """(kind, bands, structure height, width) of an aid, from its entry in the List of Lights."""
    d = description.lower()
    if "buoy" in name.lower():
        for words, kind in (("black-yellow-black", "east"), ("yellow-black-yellow", "west"),
                            ("black-yellow", "north"), ("yellow-black", "south")):
            if words in d:
                return kind, CARDINAL_BANDS[kind], 4.0, 2.0
        if "green-red-green" in d:
            return "junction", (GREEN, RED, GREEN), 4.0, 2.0
        if "red-green-red" in d:
            return "junction", (RED, GREEN, RED), 4.0, 2.0
        if d.startswith("green"):
            return "port", (GREEN,), 4.0, 2.0
        if d.startswith("red"):
            return "starboard", (RED,), 4.0, 2.0
        return "special", (WHITE, YELLOW) if "white" in d else (YELLOW,), 4.0, 2.0
    if "white" in d and "tower" in d and "skeleton tower, " not in d:
        bands = (WHITE,)
        for word, c in (("red", RED), ("green", GREEN)):
            if f"{word} bands at top and bottom" in d:
                bands = (c, WHITE, WHITE, c)
            elif f"{word} band at top" in d or f"{word} top" in d:
                bands = (c, WHITE, WHITE)
    elif "yellow" in d:
        bands = (YELLOW,)
    elif "green" in d:
        bands = (GREEN, WHITE)
    elif "red" in d and "white" in d:
        bands = (RED, WHITE)
    elif "red" in d:
        bands = (RED,)
    else:
        bands = (WHITE,) if "white" in d else (GREY,)
    major = (reach or 0) >= 12
    return "light", bands, min(11.0 if major else 5.5, max(focal or 5.0, 2.0)), 3.5 if major else 2.5
