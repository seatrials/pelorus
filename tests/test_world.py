import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import pelorus.sailrl_world as vendored
from pelorus import gulf
from pelorus.marks import Mark, look_of, rhythm
from pelorus.routing import distance_field, fill
from pelorus.world import CELL, SAFE_DEPTH, make_world


@pytest.mark.parametrize("area", ["gulf_islands", "procedural"])
def test_every_passage_is_safe_and_the_right_length(area):
    for seed in range(6):
        world, passage = make_world(np.random.default_rng(seed), area=area)
        assert world.height_at(*passage.start) < -SAFE_DEPTH and world.height_at(*passage.goal) < -SAFE_DEPTH
        assert 1990 < passage.to_go(*passage.start) < 5010
        assert passage.to_go(*passage.goal) < 60
        assert np.isfinite(passage.distance).all()
        assert len(world.marks) >= 3


def test_every_named_place_works():
    for place in gulf.PLACES:
        world, _ = make_world(np.random.default_rng(1), place=place)
        lat, lon = gulf.to_latlon(world.x0 + world.size / 2, world.y0 + world.size / 2)
        assert (lat, lon) == pytest.approx(gulf.PLACES[place], abs=0.02)


def test_the_islands_are_where_they_should_be():
    terrain, _, _ = gulf.region()
    at = lambda lat, lon: terrain[tuple(int(v / CELL) for v in reversed(gulf.to_xy(lat, lon)))] / 10
    assert at(48.8030, -123.5187) > 550                                 # Mount Maxwell, Salt Spring Island (593 m)
    assert at(48.7760, -123.3200) < -10                                 # Swanson Channel
    assert at(48.8640, -123.2900) > 0                                   # Mayne Island


def test_real_lights_are_real():
    aids = {a["name"]: a for a in gulf.region()[2]["marks"]}
    light = aids["Active Pass"]                                         # List of Lights 275, on Georgina Point
    assert (light["code"], light["colour"], light["period"], light["focal"], light["range"]) == ("Fl", "W", 10, 17.4, 17)
    assert gulf.to_latlon(light["x"], light["y"]) == pytest.approx((48.873, -123.291), abs=0.002)
    assert len(aids) > 100


def test_streams_reverse_with_the_tide():
    stream = gulf.TidalStream(*gulf.to_xy(48.700, -123.270), hour=0)    # Haro Strait
    stream.reset(np.random.default_rng(0))
    north = []
    for _ in range(24):
        north.append(float(stream.velocity(0.0, 0.0)[1]))
        stream.advance(3600)
    assert max(north) > 0.4 and min(north) < -0.4


def test_chart_and_height_agree():
    world, _ = make_world(np.random.default_rng(3))
    i, j = 40, 200
    assert world.height_at((j + 0.5) * CELL, (i + 0.5) * CELL) == pytest.approx(world.heights()[i, j], abs=1e-3)


def test_marks_from_the_list_of_lights():
    assert look_of("Fane Island", "White square tower with green top.", 8.8, 3)[1][0] == (25, 135, 65)
    assert look_of("UT light buoy", "Black-yellow-black, pillar", None, None)[0] == "east"
    assert look_of("Piers Island light buoy U12", "Red, pillar, marked “U12”.", None, None)[0] == "starboard"


@pytest.mark.parametrize("code,period,flashes", [("Fl", 4, 1), ("Fl(3)", 12, 3), ("Fl(2+1)", 6, 3), ("Q", 1, 1), ("VQ(3)", 5, 3)])
def test_a_light_can_be_timed(code, period, flashes):
    m = Mark("light", "", 0, 0, 5, 5, 2, (), code=code, period=period)
    t = np.arange(0, 60, 0.05)
    lit = np.array([m.lit(k) for k in t])
    starts = t[1:][lit[1:] & ~lit[:-1]]
    assert len(starts) == pytest.approx(60 / period * flashes, abs=flashes)
    assert rhythm(code, period)[0] == period


def test_routes_go_round():
    free = np.ones((9, 9), bool)
    free[1:, 4] = False
    dist, parent = distance_field(free, (8, 8), 10.0)
    assert dist[8, 0] > 150 and not np.isfinite(dist[5, 4])
    full, via = fill(dist, parent, 10.0)
    assert np.isfinite(full).all() and (via >= 0).all()


def test_sailrl_modules_are_untouched():
    here = Path(vendored.__file__).parent
    for name, sha in json.loads((here / "SOURCE.json").read_text())["sha256"].items():
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == sha, f"{name}: change sailrl, then sync"
