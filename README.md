# pelorus

Take a powerboat through the Gulf Islands of British Columbia with a **stopwatch, a compass and a chart**.
No GPS. A [Gymnasium](https://gymnasium.farama.org) environment for learning coastal navigation by eye.

You know where the throttle is set. You do not know how fast you are going over the ground, where the tide is
setting you, or what your compass deviation is. You work those out by looking: find a lighthouse, take its bearing over
the pelorus, find it on the chart, time the run to the next one.

![The bridge: the view, the chart, the compass and the stopwatch](docs/bridge.png)

*What a person sees. The red track is the truth, which the agent is never given.*

**Not for navigation.** The charts here are approximate; see [docs/data.md](docs/data.md).

## Start

Needs Python 3.10 or later.

```bash
git clone https://github.com/seatrials/pelorus && cd pelorus
python3 -m venv .venv && .venv/bin/pip install -e '.[play]'
.venv/bin/python examples/play.py --place active_pass
```

```python
import gymnasium as gym
import pelorus

env = gym.make("Pelorus-v0")                                               # a random passage in the Gulf Islands
env = gym.make("Pelorus-v0", place="active_pass", weather="fog")
env = gym.make("Pelorus-v0", area="procedural", obs_mode="sightings")      # new islands every episode
obs, info = env.reset(seed=0)
```

## The task

Each episode is a passage of 2 to 5 km from the departure to the destination, both marked on the chart. It ends on arrival
(within 100 m), on running aground, on leaving the chart, or after 30 minutes. Arriving pays +10, and so does the way
there, in proportion; grounding or leaving the chart costs 10, and time costs a little. `reward="sparse"` pays only at the end.

**Actions** are four numbers from -1 to 1: wheel, throttle, turning your head, and the stopwatch button.

**Observations:**

| key | what |
|---|---|
| `compass` | the heading by compass: magnetic, with an unknown deviation, and swinging in a seaway |
| `stopwatch` | seconds since you last pressed the button |
| `controls`, `pelorus` | where the wheel and throttle are, and which way you are looking |
| `chart` | a north-up picture: land, shoals, departure and destination |
| `chart_marks`, `chart_notes` | what is printed on it: each mark's position, type, height and light; the magnetic variation; the scale |
| `view` | what you see (`obs_mode="pixels"`, the default) |
| `sightings` | which charted marks you can see, and their bearings (`obs_mode="sightings"`): skips the vision problem |

`obs_mode="both"` gives both. The true position, speed, stream and wind are in `info["truth"]`, for scoring only.

## The places

- **`area="gulf_islands"`** (default): the real coast, hills, depths, lights and tidal streams, from open data. Pick a place
  or let it choose: `active_pass`, `porlier_pass`, `trincomali`, `montague`, `captain_passage`, `ganges`,
  `swanson_channel`, `plumper_sound`, `saturna`, `sansum_narrows`, `sidney`, `satellite_channel`.
- **`area="procedural"`**: invented islands, channels, buoys and lights, different every episode.

## The weather

The weather is [sailrl](https://github.com/seatrials/sailrl)'s, so a squall here is a squall there. The wind, wave, current and
weather modules are exact copies (a test checks), driven the way sailrl's race simulator drives them. Use `weather="random"`, any
sailrl preset, or your own `Conditions`.

![Active Pass on eight different days](docs/days.png)

*Clear, golden; overcast, hazy; fog, rain; dusk, night.*

| the day | what it does to you |
|---|---|
| wind | pushes the boat sideways, more the slower you go; gusts, shifts and squall fronts |
| waves | slow the boat, swing the compass and unsteady your bearings; smaller in the lee of an island |
| tidal stream | carries you with it; you can only find it from bearings |
| fog, haze, rain | hide the land and marks beyond the visibility, and shorten the reach of lights |
| night | hides the land; lights flash their real charted rhythm. Use `dt=0.25`, or quick lights look steady |

## The boat

A Boston Whaler 280 Outrage. Her particulars and speed at each engine speed come from
[onedesign](https://github.com/seatrials/onedesign), with their sources. Each episode she is up to a few percent faster
or slower than the table, as real boats are. To add another boat, add it to onedesign.

## How hard is it?

`examples/benchmark.py`, 50 passages for each number:

| weather | dead reckoning arrives, Gulf / procedural | pilot arrives, Gulf / procedural | pilot's plotting error |
|---|---:|---:|---:|
| clear | 82% / 64% | 100% / 100% | 19 m / 17 m |
| random | 68% / 56% | 96% / 94% | 29 m / 25 m |
| night | 86% / 66% | 90% / 98% | 35 m / 28 m |
| squall | 76% / 54% | 80% / 70% | 80 m / 52 m |
| fog | 82% / 56% | 84% / 60% | 65 m / 104 m |

Random actions never arrive. Dead reckoning is typically 70 to 150 m out.

- `dead_reckoner` plots a course and runs it on compass, throttle and stopwatch. It never looks out.
- `pilot` also takes bearings of charted marks and corrects its position, the stream, its compass and its speed (a Kalman filter).

Looking out is what gets you there. When little can be seen, the pilot is hardly better than dead reckoning; slowing
down, or feeling along a shore, is left for something smarter. Both use `sightings`: **nothing here has been solved from pixels yet.**

`examples/train_ppo.py` trains a recurrent PPO policy. It has only been run for a few thousand steps, to check that it
works; no trained result is claimed.

## More

- [docs/data.md](docs/data.md): where the islands come from, and what is approximate
- [AGENTS.md](AGENTS.md): how the code is laid out, for people and coding agents
- Every setting is described in `pelorus/env.py`
