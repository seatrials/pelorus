"""The parts of examples/train_rl.py that do not need torch."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("train_rl", Path(__file__).parents[1] / "examples" / "train_rl.py")
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)


def test_the_agent_is_not_shown_the_truth():
    """Move the boat and change her speed without her senses noticing: what the agents get must stay the same."""
    boat = rl.Boat("place")
    (instruments, sightings, truth), chart = boat.reset(3)
    chart = [x[None] for x in chart]
    env = boat.env
    env.compass_noise = env.weather.shelter = env._swing = 0.0                  # steady card, flat water
    before = boat.pack(env._observe(), sightings, env._info(None))
    env.boat.x += 40
    env.boat.speed += 3
    after = boat.pack(env._observe(), sightings, env._info(None))
    assert np.abs(after[2] - before[2]).max() > 1               # the truth, which goes to the critic, does change
    plot = chart[0][:, 3:5] * chart[0][:, 2:3] * 1000
    for agent in ("plot", "plain"):
        given = [rl.features(agent, [x[None] for x in seen[:2]], chart, plot, np.zeros((1, 4)), rl.Reckoning(plot))
                 for seen in (before, after)]
        assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(*given)), agent
        assert all(np.isfinite(x).all() for x in given[0])


def test_reckoning_runs_at_the_published_speed():
    boat = rl.particulars("outrage280")
    reckoning = rl.Reckoning(np.zeros((2, 2), np.float32))
    instruments = np.zeros((2, 7), np.float32)
    instruments[0, :2], instruments[1, :2] = (0, 1), (1, 0)     # north, and east
    instruments[:, 5] = 0.6
    chart = [np.array([[0, 1]] * 2, np.float32)]                # no variation
    for _ in range(100):
        run = reckoning.run(instruments, chart, np.zeros(2, bool))
    far = boat.table_speed(0.6) * rl.REPEAT
    assert run == pytest.approx(np.array([[0, far], [far, 0]]), rel=1e-3, abs=1e-3)
