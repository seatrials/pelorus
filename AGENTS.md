# AGENTS.md: notes for the next coding agent

Read `README.md` first (what it is, how to use it), then `docs/data.md` (where the islands come from and
what is approximate).

## The rules of the game

- **No position, no speed.** Nothing in the observation may give away where the boat is, how fast it goes over
  the ground, or what the wind and current are. The throttle is known; the speed is not. Hidden values go in
  `info["truth"]` only. `tests/test_env.py` checks this; extend that test when you add an observation.
- **The weather is seastate's.** [seastate](https://github.com/seatrials/seastate) is shared with sailrl, so a squall is the
  same squall in both. `pyproject.toml` pins its commit: change it there, then move the pin here and in sailrl. Only what
  a boat crossing miles of islands needs beyond it is in `pelorus/weather.py`: puffs that follow the boat, and the lee
  of the land.
- **The boats are onedesign's.** Numbers about a boat belong in onedesign's `class.yaml`, with their sources, not here.
  `pelorus/boat.py` only turns them into motion. `pyproject.toml` pins the onedesign commit.
- **Not for navigation.** Keep that warning wherever charts are described.

## Where things are

| file | what |
|---|---|
| `env.py` | the Gymnasium environment: observations, reward, endings |
| `world.py`, `routing.py` | a square of water with its marks, and a safe passage through it |
| `gulf.py`, `data/` | the Gulf Islands: terrain, lights, tidal streams |
| `marks.py` | lights, buoys, towers and summits; the rhythm of a light |
| `weather.py` | the day: seastate's, and the lee of the land |
| `boat.py` | the boat's motion |
| `view.py` | what can be seen: the picture, the sightings, how far a light carries |
| `chart.py`, `bridge.py` | the chart; the display for people |
| `navigators.py` | baselines: dead reckoning, and a pilot with a Kalman filter |
| `../examples/train_rl.py` | the trained agents behind `docs/rl.md` |

Axes are x east, y north, metres. seastate's angles (wind, waves, current) are counter-clockwise from east;
headings and bearings are clockwise from true north. Wind is "from"; waves and current are "towards".

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev,play]'
.venv/bin/python -m pytest -q
.venv/bin/python examples/benchmark.py
```

After a change to the boat, the weather or the sightings, run the benchmark: the pilot should still arrive nearly
always, and dead reckoning should still do worse. If they tie, looking out has stopped mattering.

The trained agents in `docs/rl.md` belong to the world as it was when they were trained. If you change the boat, the
weather or the sightings, score them again or train new ones, and name the seastate version; otherwise say that the
tables are out of date. In `examples/train_rl.py` the truth may reach the critic, the target for the plot, the score
and the `gps` agent, and nothing else.
