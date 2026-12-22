# How hard is it for RL?

A first set of trained agents, from December 2026, to find out what makes Pelorus hard. They are baselines, not tuned results.
All use `obs_mode="sightings"` (bearings of charted marks), not pixels, and random weather.

**Knowing where you are is the hard part.** An agent that is told its position learns to arrive nearly always within minutes.
A plain recurrent agent given the raw instruments hardly ever arrives. In between, an agent that keeps a plot, as a
navigator does, nearly matches the hand-written pilot.

## Results

Share of 400 test passages that arrived. The test passages were never used for training, except that `one` is always
the same passage, in different weather.

| navigator | one passage | Active Pass | anywhere |
|---|---:|---:|---:|
| random actions | 0% | 0.5% | 1% |
| RL, `plain` | 3% | not run | 7% |
| `dead_reckoner`, never looks out | 28% | 45% | 73% |
| **RL, `plot`** | **100%** | **95%** | **88%, 92%** (two seeds) |
| `pilot`, hand-written, takes bearings | 99% | 97% | 96% |
| RL, `gps` (a cheat) | 100% | 98% | 98% |

- **one passage**: `place="active_pass", chart_seed=0`.
- **Active Pass**: a random passage there, `place="active_pass"`.
- **anywhere**: a random passage anywhere in the Gulf Islands.

With 400 passages, a share is good to about 2 points near 95% and 5 points near 50% (95% confidence). That does not include the
difference between training runs, which only `plot` anywhere has two of.

## The agents

All are recurrent PPO (a GRU of 256), 120 boats at once, each action held for 3 seconds. Training took 12 to 50 minutes on one
machine with 20 or more threads, or 2 to 6 million simulated seconds.

| agent | what it is given |
|---|---|
| `plain` | the observation: instruments, chart labels, sightings, and a coarse chart |
| `plot` | the observation, laid out around its own plot. It runs a dead reckoning by compass, stopwatch and the boat's published speed table, and a second network estimates from the bearings how far out that is |
| `gps` | the same layout around its true position |

`plot` has more help than `plain`: the speed table, which `dead_reckoner` and `pilot` also use; a position correction taught from the
true position in training; and a critic that sees the truth in training. When tested, it uses the observation and nothing else.

## Does it look out?

The same agents, with every sighting blanked in testing:

| `plot` agent, on its own level | seeing | blindfolded | median plotting error |
|---|---:|---:|---:|
| one passage | 100% | 64% | 20 m → 77 m |
| Active Pass | 95% | 72% | 34 m → 294 m |
| anywhere (first seed) | 88% | 80% | 66 m → 168 m |

It does, but anywhere in the islands it matters less than it should. The likely reason is speed: the trained agents take about
2.4 minutes over a passage that takes the pilot 6, so the reckoning has little time to drift, and going fast costs almost
nothing. (`pilot` and `dead_reckoner` keep to 10 m/s by design, so the times are not a fair race.) Active Pass is the better
test of navigation.

## Does it carry over?

Trained on one level and tested on another, seeing:

| trained on | one passage | Active Pass | anywhere |
|---|---:|---:|---:|
| one passage | 100% | 24% | 31% |
| Active Pass | not run | 95% | 82% |
| anywhere (first seed) | 81% | 89% | 88% |

One passage can be partly memorised, so use the other two levels to compare agents.

## What is still open

- **Pixels.** Nothing here has learned from the view.
- **Without the help.** `plain` was trained once on each of two levels, with no tuning; more training or a better design may do
  much better.
- **The last few percent.** `plot` anywhere stopped improving after about 10 minutes, 4 to 8 points short of the pilot. Most
  of its failures are groundings.

## Run it

```bash
pip install -e '.[rl]'
python examples/train_rl.py baselines --level place
python examples/train_rl.py train --agent plot --level place --minutes 50 --out runs/rl/plot_place
python examples/train_rl.py test --out runs/rl/plot_place --also any
```

Training stops on the clock, and the learning rate falls with it, so a slower machine needs more minutes. The trained agents
are not in the repository. Those above were trained with earlier drafts of this script; from the same seed, it takes the
same steps as the draft that trained `plot`.
