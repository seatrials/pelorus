"""The day must mean here what it means in sailrl, and must reach the boat, the compass and the eye."""

import numpy as np
import pytest
from seastate import PRESETS, Day
from seastate.wind import AnalyticalWind

from pelorus import PelorusEnv, view
from pelorus.boat import Boat, particulars
from pelorus.gulf import PLACES
from pelorus.weather import BoatWind, Weather
from pelorus.world import make_world


@pytest.fixture(scope="module")
def place():
    return make_world(np.random.default_rng(0), place="active_pass")


def day(place, weather, **kw):
    w = Weather(weather, **kw)
    w.reset(np.random.default_rng(5), place[0], *place[1].start)
    return w


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_presets_are_sailrls(place, name):
    assert day(place, name).conditions == PRESETS[name]


def test_random_days_are_the_shared_ones(place):
    """The same seed and wind give the sky and sea that seastate gives, as in sailrl."""
    ours, shared = Weather("random", wind_speed=9.0), Day(BoatWind(9.0, center=place[1].start), weather="random")
    for seed in range(5):
        ours.reset(np.random.default_rng(seed), place[0], *place[1].start)
        shared.reset(np.random.default_rng(seed))
        assert ours.conditions == shared.conditions
        assert ours.waves.fetch == shared.waves.fetch
        assert np.array_equal(ours.waves.components.amplitude, shared.waves.components.amplitude)


def test_every_passage_starts_from_the_weather_asked_for(place):
    w = Weather("overcast")
    for seed in range(3):
        w.reset(np.random.default_rng(seed), place[0], *place[1].start)
        assert w.conditions == PRESETS["overcast"]
        for _ in range(100):
            w.advance(1.0)
            w.step(1.0, *place[1].start)
        assert w.conditions != PRESETS["overcast"]


def test_night_stays_night(place):
    w = day(place, "night")
    for _ in range(50):
        w.step(1.0, *place[1].start)
    assert w.conditions.palette()["night"] == 1.0


def test_wind_from_any_side_and_puffs_keep_up(place):
    w = day(place, "clear", wind_speed=8.0, wind_from=0.0)              # seastate angle: from the east
    u, v = np.mean([w.wind_at(x, 0.0) for x in range(0, 3000, 50)], axis=0)
    assert u < -6 and abs(v) < 3
    for k in range(200):
        w.advance(1.0)
        w.step(1.0, 20.0 * k, 0.0)
    assert np.hypot(*(w.wind.puff_xy - w.wind.center).T).max() < 2 * w.wind.area_radius


def test_gusts_are_as_strong_as_sailrls():
    """The travelling patch must not change the wind: same mean, same spread, over many days."""
    at = np.random.default_rng(1).uniform(-200, 200, (8, 2))

    def days(wind, speed):
        out = []
        for seed in range(30):
            wind.reset(np.random.default_rng(seed))
            felt = []
            for k in range(60):
                x = speed * 2.0 * k
                wind.advance(2.0)
                if speed:
                    wind.follow(x, 200.0)
                felt.append(np.hypot(*wind.velocity(x + at[:, 0], 200 + at[:, 1])))
            out.append((np.mean(felt), np.std(felt)))
        return np.mean(out, axis=0)
    theirs = days(AnalyticalWind(speed_range=(10.0, 10.0)), 0)
    for speed in (0, 10):
        assert days(BoatWind(10.0, center=(0.0, 200.0)), speed) == pytest.approx(theirs, rel=0.2)
    assert theirs[0] == pytest.approx(10.0, abs=0.5)


def test_the_land_gives_a_lee(place):
    w = day(place, "squall", wind_speed=12.0)
    world = place[0]
    shelter = []
    for x, y in np.random.default_rng(1).uniform(0, world.size, (200, 2)):
        if world.height_at(x, y) < -3:
            w._shelter(x, y)
            shelter.append(w.shelter)
    assert min(shelter) < 0.35 < 0.45 < max(shelter) <= 1.0


def steady(heading=0.0, throttle=0.6, **kw):
    b = Boat(0, 0, heading)
    for _ in range(300):
        b.step(0, throttle, 0.5, **kw)
    return b


def test_calm_water_gives_the_table_speed():
    m = particulars()
    assert steady(throttle=3500 / 6300).speed == pytest.approx(25.5 * 0.5144, abs=0.05)         # BoatTEST's row
    assert m.table_speed(m.throttle_for(10.0)) == pytest.approx(10.0)
    b = Boat(0, 0, 0)                                                   # and 0 to 30 mph in about 8.5 s
    for _ in range(17):
        b.step(0, 1.0, 0.5)
    assert b.speed == pytest.approx(13.4, abs=1.0)


def test_weather_moves_the_boat():
    calm = steady()
    assert steady(wave_height=1.0, waves_to=np.pi).speed < steady(wave_height=1.0, waves_to=0.0).speed < calm.speed
    assert steady(current=(1.0, 0.0)).over_ground[0] == pytest.approx(1.0, abs=0.01)
    assert steady(throttle=0.0, wind=(10.0, 0.0)).x > steady(wind=(10.0, 0.0)).x > 0             # a stopped boat blows more


def test_a_seaway_swings_the_compass():
    def swing(weather):
        env = PelorusEnv(place="active_pass", weather=weather, obs_mode="sightings", weather_drift=False)
        env.reset(seed=2)
        env.weather.shelter = 1.0
        out = []
        for _ in range(300):
            env.weather._shelter = lambda x, y: None
            env._observe()
            out.append(env._swing)
        return np.std(out)
    assert swing("squall") > 1.5 * swing("clear")


def test_fog_hides_marks_and_land(place):
    world, passage = place
    x, y = passage.start
    seen = {}
    for name in ("clear", "fog"):
        w = day(place, name)
        found, _ = view.sight(world, x, y, 0.0, w, fov=2 * np.pi)
        seen[name] = found.sum()
        d = np.array([np.hypot(m.x - x, m.y - y) for m in world.marks])
        assert not (found & (d > w.conditions.visibility)).any()
    assert seen["fog"] < seen["clear"]


def test_fog_leaves_no_outline_of_the_land(place):
    """Land well beyond the visibility must look like the sky behind it, or the picture gives it away."""
    from pelorus.world import World
    world, passage = place
    x, y = passage.start
    fog = day(place, PRESETS["fog"].replace(visibility=150.0))
    empty = World("procedural", world.cells, np.full((world.cells,) * 2, -500, np.int16))
    far = [a for a in np.radians(range(0, 360, 5))
           if not (world.height_at(x + np.arange(5, 600, 5) * np.sin(a), y + np.arange(5, 600, 5) * np.cos(a)) > 0).any()]
    assert far
    for a in far:
        with_land, without = (view.render(k, x, y, a, fog, size=(64, 8), fov=np.radians(2)).astype(int) for k in (world, empty))
        assert np.abs(with_land - without).max() <= 2


def test_lights_carry_by_allards_law():
    assert view.light_carries(4.9 * 1852, 5.0, 24000.0) and not view.light_carries(5.4 * 1852, 5.0, 24000.0)
    assert not view.light_carries(2 * 1852, 17.0, 350.0)                # not even a major light through fog


def test_lights_work_at_night_only():
    for weather, at_night in (("night", True), ("clear", False)):
        env = PelorusEnv(place="active_pass", weather=weather, obs_mode="sightings", dt=0.25, fov_deg=360)
        env.reset(seed=3)
        summits = np.array([m.kind == "summit" for m in env.world.marks])
        seen = np.zeros(len(summits), int)
        for _ in range(80):
            seen += env.step([0, -1, 0, -1])[0]["sightings"][:len(summits), 0].astype(int)
        assert seen.any()
        assert bool(seen[summits].any()) != at_night
        if at_night:                                                    # and they flash
            assert (seen < 80).all()


def test_places_are_listed():
    assert len(PLACES) >= 10
