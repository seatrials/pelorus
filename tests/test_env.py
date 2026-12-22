import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import pelorus  # noqa: F401  (registers the environment)
from pelorus import PelorusEnv
from pelorus.chart import LAND, MAGENTA
from pelorus.navigators import DeadReckoner, Pilot


@pytest.mark.parametrize("area,obs_mode", [("gulf_islands", "both"), ("procedural", "pixels")])
def test_gymnasium_accepts_it(area, obs_mode):
    check_env(gym.make("Pelorus-v0", area=area, obs_mode=obs_mode, max_time=20).unwrapped, skip_render_check=True)


def run(seed, steps=25, **kw):
    env = PelorusEnv(obs_mode="both", **kw)
    out = [env.reset(seed=seed)[0]]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        out.append(env.step(rng.uniform(-1, 1, 4))[0])
    return out


@pytest.mark.parametrize("area", ["gulf_islands", "procedural"])
def test_same_seed_same_passage(area):
    for a, b in zip(run(7, area=area), run(7, area=area)):
        assert all(np.array_equal(a[k], b[k]) for k in a)


def test_nothing_gives_the_position_away():
    """Move the boat without its senses noticing: what is left must not change with position."""
    env = PelorusEnv(obs_mode="sightings", weather="fog", compass_noise_deg=0)
    obs, _ = env.reset(seed=4)
    assert set(obs) == {"compass", "stopwatch", "pelorus", "controls", "chart", "chart_marks", "chart_notes", "sightings"}
    env.weather.shelter = env._swing = 0.0                                  # flat water, steady card
    before = env._observe()
    env.boat.x += 40
    env.boat.speed += 3
    after = env._observe()
    for k in set(obs) - {"sightings"}:
        assert np.allclose(before[k], after[k], atol=1e-5), k


def test_the_chart_shows_the_plan_and_not_the_boat():
    env = PelorusEnv(obs_mode="sightings")
    obs, _ = env.reset(seed=1)
    chart = obs["chart"]
    x, y = env.passage.goal
    assert tuple(chart[int(128 - y / env.world.size * 128), int(x / env.world.size * 128)]) == MAGENTA
    assert (chart == LAND).all(-1).any()
    for _ in range(20):
        after = env.step([0, 1, 0, -1])[0]["chart"]
    assert np.array_equal(chart, after)


def test_stopwatch_restarts_on_the_press_only():
    env = PelorusEnv(obs_mode="sightings")
    env.reset(seed=1)
    read = lambda button: float(env.step([0, -1, 0, button])[0]["stopwatch"][0])
    assert [read(-1), read(-1), read(1), read(1), read(-1), read(1)] == [1, 2, 1, 2, 3, 1]


def test_wheel_look_and_compass_turn_the_right_way():
    env = PelorusEnv(obs_mode="sightings", weather="clear", wind_speed=2.0, compass_noise_deg=0, deviation_deg=0)
    env.reset(seed=5)
    first = env.compass
    for _ in range(4):
        obs = env.step([0.3, 0.0, 0.5, -1])[0]
    assert 0 < np.angle(np.exp(1j * (env.compass - first))) < np.pi         # clockwise
    assert obs["pelorus"][0] > 0                                            # to starboard
    true = env.boat.heading - env.world.variation
    assert np.cos(env.compass - true) > 0.999


def test_reward_adds_up():
    env = PelorusEnv(obs_mode="sightings", weather="clear")
    obs, _ = env.reset(seed=0)
    pilot, total, done = Pilot().reset(obs), 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(pilot.act(obs))
        total, done = total + reward, terminated or truncated
    assert info["is_success"]
    assert 18 < total < 20.1                                                # 10 for the way, 10 for arriving, less the time


def test_running_aground_and_off_the_chart_end_it():
    env = PelorusEnv(obs_mode="sightings", place="active_pass", weather="clear", reward="sparse")
    ends = set()
    for seed in range(12):
        env.reset(seed=seed)
        done = False
        while not done:
            _, reward, terminated, truncated, info = env.step([0, 1, 0, -1])
            done = terminated or truncated
        ends.add(info["outcome"])
        assert reward == (10 if info["is_success"] else -10)
    assert {"aground", "off the chart"} <= ends


@pytest.mark.parametrize("area", ["gulf_islands", "procedural"])
def test_looking_out_beats_dead_reckoning(area):
    error = {}
    for who in (DeadReckoner, Pilot):
        env, arrived, misses = PelorusEnv(area=area, obs_mode="sightings", weather="clear"), 0, []
        for seed in range(6):
            obs, info = env.reset(seed=seed)
            nav, done = who().reset(obs), False
            while not done:
                action = nav.act(obs)
                misses.append(np.hypot(*(nav.state[:2] - np.array(info["truth"]["position"]))))
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            arrived += info["is_success"]
        error[who] = np.median(misses)
    assert arrived >= 5                                                     # the pilot, the last to run
    assert error[Pilot] < 0.6 * error[DeadReckoner]


def test_a_picture_of_the_bridge():
    env = PelorusEnv(render_mode="rgb_array")
    env.reset(seed=1)
    frame = env.render()
    assert frame.dtype == np.uint8 and frame.shape == (896, 1024, 3) and frame.std() > 20


@pytest.mark.parametrize("bad", [dict(area="mars"), dict(place="nowhere"), dict(weather="hail"), dict(obs_mode="gps"),
                                 dict(chart_px=100), dict(dt=0), dict(boat="j105"), dict(reward="lots"),
                                 dict(area="procedural", place="sidney")])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        PelorusEnv(**bad).reset(seed=0)
