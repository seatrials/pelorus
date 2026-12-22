"""How hard is Pelorus for RL? Recurrent PPO, with three kinds of agent on three levels.

    pip install -e '.[rl]'
    python examples/train_rl.py baselines --level place
    python examples/train_rl.py train --agent plot --level place --minutes 50 --out runs/rl/plot_place
    python examples/train_rl.py test --out runs/rl/plot_place            # seeing, then blindfolded

The agents:

    gps     is told its true position. A cheat, to measure boat handling and pilotage alone
    plot    has no GPS. It runs a dead reckoning by compass, stopwatch and the boat's published speed table, and
            learns to correct it from the bearings it sees. In training the correction is taught from the true
            position; in testing the agent uses the observation and nothing else
    plain   has no GPS, no plot and no help from the truth: instruments, labels, a coarse chart and a memory

The levels: `one` is one fixed passage in Active Pass, `place` a random passage there, `any` a random passage anywhere
in the Gulf Islands. The weather is always random. All agents use `sightings`, not pixels.

Results, and what they mean: docs/rl.md.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread for each environment process; torch has --threads

import numpy as np

from pelorus import PelorusEnv
from pelorus.boat import particulars
from pelorus.chart import LAND, SHOAL
from pelorus.navigators import NAVIGATORS

LEVELS = {"one": dict(place="active_pass", chart_seed=0), "place": dict(place="active_pass"), "any": dict()}
REPEAT = 3                          # s, how long each action is held; what is sighted meanwhile is merged
EVAL_SEED = 1_000_000               # test passages start here; training seeds start at 10 million
HIDDEN = 256
OUTCOMES = ("arrived", "aground", "off the chart", "out of time")


def make(level):
    return PelorusEnv(obs_mode="sightings", weather="random", **LEVELS[level])


def angle(sin_cos):
    return np.arctan2(sin_cos[..., 0], sin_cos[..., 1])


# ------------------------------------------------------------------------------------------------- many boats at once

class Boat:
    """One environment with held actions. What the agent may see and the truth are kept apart."""

    def __init__(self, level):
        self.env = make(level)

    def pack(self, obs, sightings, info):
        instruments = np.concatenate([obs["compass"], obs["pelorus"], obs["controls"],
                                      np.minimum(obs["stopwatch"] / 60, 30)]).astype(np.float32)
        t = info["truth"]
        truth = np.array([*t["position"], np.sin(t["heading"]), np.cos(t["heading"]), t["speed"] / 10, *t["current"],
                          t["distance_to_go"] / 1000, self.env.t / 1800, *(np.array(t["wind"]) / 10)], np.float32)
        return instruments, sightings, truth

    def reset(self, seed):
        obs, info = self.env.reset(seed=int(seed))
        picture = obs["chart"][::-1]                        # south first, like y
        danger = np.any([(picture == np.array(c, np.uint8)).all(-1) for c in (LAND, SHOAL)], 0).astype(np.uint8)
        return self.pack(obs, obs["sightings"], info), (obs["chart_notes"], obs["chart_marks"], danger)

    def step(self, action):
        total, seen, last = 0.0, None, None
        for _ in range(REPEAT):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += reward
            now, compass = obs["sightings"].copy(), angle(obs["compass"])
            if seen is not None:                            # keep marks seen a moment ago, turned with the boat
                old = (seen[:, 0] > 0) & (now[:, 0] == 0)
                relative = angle(seen[old, 1:]) + last - compass
                now[old] = np.stack([np.ones(old.sum()), np.sin(relative), np.cos(relative)], 1)
            seen, last = now, compass
            if terminated or truncated:
                break
        return self.pack(obs, seen, info), total, terminated or truncated, info


def boat_worker(pipe, level, ids, n, base):
    boats, episodes = [Boat(level) for _ in ids], [0] * len(ids)

    def fresh(k):
        episodes[k] += 1
        return boats[k].reset(base + ids[k] + n * (episodes[k] - 1))

    while True:
        command, actions = pipe.recv()
        if command == "reset":
            pipe.send([fresh(k) for k in range(len(ids))])
        elif command == "step":
            out = []
            for k, action in enumerate(actions):
                state, reward, done, info = boats[k].step(action)
                end = chart = None
                if done:
                    end = info["outcome"], info["truth"]["time"]
                    state, chart = fresh(k)
                out.append((state, reward, done, end, chart))
            pipe.send(out)
        else:
            return


class Fleet:
    """`n` boats spread over `jobs` processes. A finished passage is followed at once by a new one."""

    def __init__(self, level, n, jobs, base):
        self.n, context = n, mp.get_context("spawn")
        self.groups, self.pipes = [list(range(j, n, jobs)) for j in range(min(jobs, n))], []
        for ids in self.groups:
            ours, theirs = context.Pipe()
            context.Process(target=boat_worker, args=(theirs, level, ids, n, base), daemon=True).start()
            self.pipes.append(ours)

    def reset(self):
        """(instruments, sightings), truth. The charts are in `self.chart`."""
        for pipe in self.pipes:
            pipe.send(("reset", None))
        states, charts = [None] * self.n, [None] * self.n
        for ids, pipe in zip(self.groups, self.pipes):
            for i, (state, chart) in zip(ids, pipe.recv()):
                states[i], charts[i] = state, chart
        self.chart = [np.stack(x) for x in zip(*charts)]
        *obs, truth = (np.stack(x) for x in zip(*states))
        return obs, truth

    def step(self, actions):
        """(instruments, sightings), truth, reward, done, and (outcome, seconds) for each boat that finished."""
        for ids, pipe in zip(self.groups, self.pipes):
            pipe.send(("step", actions[ids]))
        states, ends = [None] * self.n, [None] * self.n
        reward, done = np.zeros(self.n, np.float32), np.zeros(self.n, bool)
        for ids, pipe in zip(self.groups, self.pipes):
            for i, (state, r, d, end, chart) in zip(ids, pipe.recv()):
                states[i], reward[i], done[i], ends[i] = state, r, d, end
                if chart is not None:
                    for array, new in zip(self.chart, chart):
                        array[i] = new
        *obs, truth = (np.stack(x) for x in zip(*states))
        return obs, truth, reward, done, ends

    def close(self):
        for pipe in self.pipes:
            pipe.send(("close", None))


# --------------------------------------------------------------------------- what the networks are given

class Reckoning:
    """Dead reckoning for a batch of boats: what the `dead_reckoner` baseline knows, and no fixes."""

    def __init__(self, start):
        self.position, self.steps, self.speed = start.copy(), np.zeros(len(start)), np.zeros(len(start))
        boat = particulars("outrage280")
        self.lag, self.throttle = boat.lag, np.linspace(0, 1, 201)
        self.table = np.array([float(boat.table_speed(float(t))) for t in self.throttle])

    def run(self, instruments, chart, new):
        """One held action later. `new` boats have just begun a passage. Returns how far each has run, in metres."""
        self.speed[new] = 0
        self.steps = np.where(new, 0, self.steps + 1)
        for _ in range(REPEAT):
            wanted = np.interp(instruments[:, 5], self.throttle, self.table)
            self.speed += (wanted - self.speed) * (1 - np.exp(-1 / self.lag)) * ~new
        heading = angle(instruments[:, :2]) + angle(chart[0][:, :2])
        run = np.stack([self.speed * REPEAT * np.sin(heading), self.speed * REPEAT * np.cos(heading)], 1)
        self.position = self.position + run.astype(np.float32)
        return run.astype(np.float32)


RAYS = np.linspace(0, 2 * np.pi, 24, endpoint=False)
RANGES = np.geomspace(50, 4000, 10)


def features(agent, obs, chart, plot, previous, reckoning):
    """Numbers for the networks: for the boat [n, G], for each mark [n, M, F], and which marks are charted [n, M].

    `plot` is where the agent believes it is [n, 2], metres. Only gps is given the truth there; plain ignores it.
    """
    instruments, sightings = obs
    notes, marks, danger = chart
    n, size, charted = len(instruments), notes[:, 2:3] * 1000, marks[:, :, 0]
    heading = angle(instruments[:, :2]) + angle(notes[:, :2])
    goal, start = notes[:, 5:7] * size, notes[:, 3:5] * size
    if agent == "plain":
        coarse = danger.reshape(n, 16, 8, 16, 8).mean((2, 4)).reshape(n, -1)
        boat = [instruments, notes[:, :2], size / 10000, notes[:, 3:7], (goal - start) / 5000, previous, coarse]
        each = [marks[:, :, 1:], sightings]
        return np.concatenate(boat, 1).astype(np.float32), np.concatenate(each, 2).astype(np.float32), charted

    # the destination, from the plot
    to_go = goal - plot
    distance = np.hypot(to_go[:, 0], to_go[:, 1])
    bearing = np.arctan2(to_go[:, 0], to_go[:, 1]) - heading
    # the chart round the plot, heading up: is there land or a shoal at each range along each ray?
    along = heading[:, None] + RAYS
    x = plot[:, 0, None, None] + np.sin(along)[:, :, None] * RANGES
    y = plot[:, 1, None, None] + np.cos(along)[:, :, None] * RANGES
    cells = 128 / size[:, :, None]
    row, column = np.floor(y * cells).astype(int), np.floor(x * cells).astype(int)
    rays = danger[np.arange(n)[:, None, None], row.clip(0, 127), column.clip(0, 127)] * 1.0
    rays[(row < 0) | (column < 0) | (row > 127) | (column > 127)] = 1.0
    boat = [instruments,
            np.stack([np.sin(bearing), np.cos(bearing), np.minimum(distance, 10000) / 5000, np.exp(-distance / 200),
                      np.sin(heading), np.cos(heading)], 1),
            to_go / 5000, plot / size, size / 10000, previous, (plot - reckoning.position) / 500 * (agent == "plot"),
            reckoning.steps[:, None] / 100, rays.reshape(n, -1)]

    # each mark: its bearing as seen, its bearing if the plot were right, and how far that difference moves the plot
    dx, dy = marks[:, :, 1] * size - plot[:, :1], marks[:, :, 2] * size - plot[:, 1:]
    away, expected = np.hypot(dx, dy) + 1, np.arctan2(dx, dy) - heading[:, None]
    surprise = (angle(sightings[:, :, 1:]) - expected + np.pi) % (2 * np.pi) - np.pi
    surprise = np.clip(surprise, -1, 1) * sightings[:, :, 0]
    offset = np.clip(surprise * away / 200, -5, 5)
    true_bearing = expected + heading[:, None]
    each = [np.stack([sightings[:, :, 0], sightings[:, :, 1], sightings[:, :, 2], np.sin(expected), np.cos(expected),
                      away / 5000, np.exp(-away / 500), surprise * 5, offset * np.cos(true_bearing),
                      offset * np.sin(true_bearing)], 2),
            marks[:, :, 3:10]]
    return np.concatenate(boat, 1).astype(np.float32), np.concatenate(each, 2).astype(np.float32), charted


def critic_view(truth, chart):
    """The truth, with the position as the way left to the destination. For the critic, in training only."""
    out, notes = truth.copy(), chart[0]
    out[:, :2] = (notes[:, 5:7] * notes[:, 2:3] * 1000 - truth[:, :2]) / 5000
    return out


def build(boat_dim, mark_dim, truth_dim, agent):
    import torch
    from torch import nn

    def mlp(*dims):
        layers = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU()]
        return nn.Sequential(*layers)

    class Net(nn.Module):
        """Marks pooled, then a GRU. One is the helm (`pi`, `v`); plot has a second, which keeps the plot (`fix`)."""

        def __init__(self):
            super().__init__()
            self.marks, self.body = mlp(mark_dim, 64, 64), mlp(boat_dim + 128, 256, 256)
            self.gru, self.post = nn.GRU(256, HIDDEN), mlp(HIDDEN + 256, 256)
            self.pi, self.logstd = nn.Linear(256, 4), nn.Parameter(torch.full((4,), -0.5))
            self.fix = nn.Linear(256, 4)
            self.v = nn.Sequential(mlp(256 + (truth_dim if agent != "plain" else 0), 256), nn.Linear(256, 1))
            for layer in (self.pi, self.fix):
                nn.init.orthogonal_(layer.weight, 0.01)
                nn.init.zeros_(layer.bias)

        def forward(self, boat, marks, charted, memory, begins, truth=None):
            """All [T, n, ...]; `begins` is 1 on the first step of a passage. The value is given only with `truth`."""
            e, w = self.marks(marks), charted[..., None]
            mean = (e * w).sum(2) / w.sum(2).clamp(min=1)
            most = (e - 1e3 * (1 - w)).amax(2).clamp(min=-10)
            x, out = self.body(torch.cat([boat, mean, most], -1)), []
            for t in range(len(x)):
                o, memory = self.gru(x[t:t + 1], memory * (1 - begins[t])[None, :, None])
                out.append(o)
            z = self.post(torch.cat([torch.cat(out), x], -1))
            value = None
            if truth is not None:
                value = self.v(z if agent == "plain" else torch.cat([z, truth], -1))[..., 0]
            return self.pi(z).tanh() * 1.2, value, self.fix(z), memory

    return Net()


class Crew:
    """The agents aboard: their networks, and all they carry from one decision to the next.

    The truth comes in at one place, `believed`, and only for gps.
    """

    def __init__(self, agent, fleet, obs, truth, device):
        import torch
        self.torch, self.agent, self.device, self.fleet = torch, agent, device, fleet
        self.plot = self.believed(truth)
        self.reckoning = Reckoning(self.plot)
        self.previous, self.begins = np.zeros((fleet.n, 4), np.float32), np.ones(fleet.n, np.float32)
        self.memory = self.plot_memory = torch.zeros(1, fleet.n, HIDDEN, device=device)
        self.helm = self.plotter = None

    def believed(self, truth):
        """Where a boat is at the start: on the departure mark. For gps, where it really is."""
        notes = self.fleet.chart[0]
        return (truth[:, :2] if self.agent == "gps" else notes[:, 3:5] * (notes[:, 2:3] * 1000)).copy()

    def tensor(self, x):
        return self.torch.as_tensor(np.asarray(x), device=self.device)

    def features(self, obs, plot):
        return features(self.agent, obs, self.fleet.chart, plot, self.previous, self.reckoning)

    def fix(self, obs):
        """plot only: read the bearings, and put the plot where the dead reckoning and the correction say."""
        given = self.features(obs, self.reckoning.position)
        with self.torch.no_grad():
            _, _, out, self.plot_memory = self.plotter(*(self.tensor(x)[None] for x in given), self.plot_memory,
                                                       self.tensor(self.begins)[None])
        error = 100 * np.clip(out[0, :, :2].cpu().numpy(), -15, 15)
        self.plot = (self.reckoning.position + error).astype(np.float32)
        return given

    def decide(self, given, truth=None):
        """The mean action, and the critic's value if it is shown the truth."""
        with self.torch.no_grad():
            mean, value, _, self.memory = self.helm(
                *(self.tensor(x)[None] for x in given), self.memory, self.tensor(self.begins)[None],
                None if truth is None else self.tensor(truth)[None])
        return mean[0], None if value is None else value[0]

    def moved(self, action, obs, truth, done):
        """After a step: run the dead reckoning on, and start again on the boats that have a new passage."""
        self.previous = action.astype(np.float32)
        self.previous[done], self.begins = 0, done.astype(np.float32)
        start = self.believed(truth)
        if self.agent == "gps":
            self.plot = start
            return
        run = self.reckoning.run(obs[0], self.fleet.chart, done)
        self.plot = np.where(done[:, None], start, self.plot + run)
        self.reckoning.position = np.where(done[:, None], start, self.reckoning.position)


# ------------------------------------------------------------------------------------------------------------ testing

def summary(ends, error=None):
    out = {o: float(np.mean([e[0] == o for e in ends])) for o in OUTCOMES}
    minutes = [e[1] / 60 for e in ends if e[0] == "arrived"]
    out.update(passage_min=float(np.mean(minutes)) if minutes else None, n=len(ends))
    if error is not None:
        out["plot_error_m"] = float(np.median(error))
    return out


def evaluate(helm, plotter, agent, level, jobs, device, passages=200, blind=False):
    """The test passages, 100 at a time, with no noise on the actions. The truth is used to keep score, and by gps."""
    n = 100
    fleet = Fleet(level, n, jobs, EVAL_SEED)
    obs, truth = fleet.reset()
    crew = Crew(agent, fleet, obs, truth, device)
    crew.helm, crew.plotter = helm, plotter
    each, ends, errors = passages // n, [[] for _ in range(n)], []
    while min(map(len, ends)) < each:
        if blind:
            obs[1] = obs[1] * 0
        if plotter:
            crew.fix(obs)
        action = crew.decide(crew.features(obs, crew.plot))[0].cpu().numpy().clip(-1, 1)
        counts = np.array([len(e) < each for e in ends])
        errors.append(np.hypot(*(crew.plot - truth[:, :2]).T)[counts])
        obs, truth, _, done, finished = fleet.step(action)
        crew.moved(action, obs, truth, done)
        for i in np.flatnonzero(done & counts):
            ends[i].append(finished[i])
    fleet.close()
    return summary([e for boat in ends for e in boat], np.concatenate(errors) if agent == "plot" else None)


def test(args):
    """A trained agent on the test passages, seeing and blindfolded (every sighting blanked)."""
    import torch
    torch.set_num_threads(args.threads)
    device = "cuda" if args.cuda else "cpu"
    saved = torch.load(f"{args.out}.pt", map_location=device, weights_only=True)
    agent, nets = saved["args"]["agent"], []
    for weights in (saved["net"], saved["loc"]):
        nets.append(build(*saved["dims"], agent).to(device) if weights else None)
        if weights:
            nets[-1].load_state_dict(weights)
    for level in [saved["args"]["level"], *args.also]:
        for blind in (False, True):
            result = evaluate(*nets, agent, level, args.jobs, device, args.passages, blind)
            print(json.dumps(dict(who=Path(args.out).name, level=level, blind=blind, **result)), flush=True)


def baseline(job):
    who, level, seed = job
    env, rng, done, errors = make(level), np.random.default_rng(seed), False, []
    obs, info = env.reset(seed=EVAL_SEED + seed)
    navigator = NAVIGATORS[who]().reset(obs) if who in NAVIGATORS else None
    while not done:
        action = navigator.act(obs) if navigator else rng.uniform(-1, 1, 4)
        if navigator:
            errors.append(np.hypot(*(navigator.state[:2] - np.array(info["truth"]["position"]))))
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return who, (info["outcome"], info["truth"]["time"]), errors


def baselines(args):
    """The hand-written navigators, and random actions, on the same test passages."""
    who = ("random", "dead_reckoner", "pilot")
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        rows = pool.map(baseline, [(w, args.level, s) for w in who for s in range(args.passages)], chunksize=2)
    for w in who:
        ends, errors = [r[1] for r in rows if r[0] == w], [r[2] for r in rows if r[0] == w]
        result = summary(ends, None if w == "random" else np.concatenate(errors))
        print(json.dumps(dict(who=w, level=args.level, **result)), flush=True)


# ----------------------------------------------------------------------------------------------------------- training

GAMMA, LAMBDA, REWARD_SCALE = 0.998, 0.95, 0.2


def advantages(reward, value, last, done):
    out, run = np.zeros_like(reward), 0
    for t in reversed(range(len(reward))):
        following = last if t == len(reward) - 1 else value[t + 1]
        live = 1 - done[t]
        run = reward[t] + GAMMA * following * live - value[t] + GAMMA * LAMBDA * live * run
        out[t] = run
    return out


def learn_helm(net, optimizer, batch, memory, args, rng):
    """PPO. Boats are the unit of a minibatch, so that each keeps its own memory in order."""
    import torch
    returns = batch["advantage"] + batch["value"]
    advantage = batch["advantage"]
    advantage, kls = (advantage - advantage.mean()) / (advantage.std() + 1e-6), []
    for _ in range(args.epochs):
        for some in np.array_split(rng.permutation(args.envs), args.minibatches):
            i = torch.as_tensor(some, device=memory.device)
            b = {k: x[:, i] for k, x in batch.items()}
            mean, value, _, _ = net(b["boat"], b["marks"], b["charted"], memory[:, i], b["begins"], b["truth"])
            policy = torch.distributions.Normal(mean, net.logstd.exp())
            logp = policy.log_prob(b["action"]).sum(-1)
            ratio, adv = (logp - b["logp"]).exp(), advantage[:, i]
            loss = (-torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.5 * (value - returns[:, i]).pow(2).mean() - args.entropy * policy.entropy().sum(-1).mean())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                net.logstd.clamp_(-2.5, 0.0)
                kls.append(float((b["logp"] - logp).mean()))
        if np.mean(kls[-args.minibatches:]) > 0.03:
            break
    return float(np.mean(kls))


def learn_plot(net, optimizer, replay, args, rng):
    """Supervised: how far out is the dead reckoning (in 100 m), and what is the stream? From this batch and old ones."""
    import torch
    for epoch in range(6):
        for some in np.array_split(rng.permutation(args.envs), args.minibatches):
            batch, memory = replay[-1] if epoch == 0 else replay[rng.integers(len(replay))]
            i = torch.as_tensor(some, device=memory.device)
            b = {k: batch[k][:, i] for k in ("plot_boat", "plot_marks", "charted", "begins", "error")}
            guess = net(b["plot_boat"], b["plot_marks"], b["charted"], memory[:, i], b["begins"])[2]
            loss = (torch.nn.functional.smooth_l1_loss(guess[..., :2], b["error"][..., :2], beta=0.5)
                    + 0.3 * (guess[..., 2:] - b["error"][..., 2:]).pow(2).mean())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()


def train(args):
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng, device, n = np.random.default_rng(args.seed), "cuda" if args.cuda else "cpu", args.envs
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(f"{args.out}.jsonl", "a")

    def note(row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)

    fleet = Fleet(args.level, n, args.jobs, 10_000_000 * (args.seed + 1))
    obs, truth = fleet.reset()
    crew = Crew(args.agent, fleet, obs, truth, device)
    boat, marks, _ = crew.features(obs, crew.plot)
    dims = boat.shape[1], marks.shape[2], truth.shape[1]
    helm = crew.helm = build(*dims, args.agent).to(device)
    helm_optimizer = torch.optim.Adam(helm.parameters(), 3e-4, eps=1e-5)
    plotter, replay = None, []
    if args.agent == "plot":
        plotter = crew.plotter = build(*dims, args.agent).to(device)
        plot_optimizer = torch.optim.Adam(plotter.parameters(), 5e-4)

    began, limit, next_test = time.time(), args.minutes * 60, args.eval_every * 60
    seconds = iteration = 0
    recent = []
    while time.time() - began < limit:
        left = 1 - (time.time() - began) / limit
        helm_optimizer.param_groups[0]["lr"] = 3e-4 * max(0.15, left)
        memory, plot_memory, rows, errors = crew.memory, crew.plot_memory, [], []
        for _ in range(args.horizon):
            row = dict(truth=critic_view(truth, fleet.chart), begins=crew.begins)
            if plotter:
                row["plot_boat"], row["plot_marks"], _ = crew.fix(obs)
                out = truth[:, :2] - crew.reckoning.position
                row["error"] = np.concatenate([(out / 100).clip(-15, 15), truth[:, 5:7]], 1)
                errors.append(np.hypot(*(crew.plot - truth[:, :2]).T)[n // 2:])
            row["boat"], row["marks"], row["charted"] = given = crew.features(obs, crew.plot)
            mean, value = crew.decide(given, row["truth"])
            std = helm.logstd.detach().exp()
            action = mean + std * torch.randn_like(mean)
            row["logp"] = torch.distributions.Normal(mean, std).log_prob(action).sum(-1).cpu().numpy()
            row["value"], row["action"] = value.cpu().numpy(), action.cpu().numpy()
            taken = row["action"].clip(-1, 1)
            obs, truth, reward, done, ends = fleet.step(taken)
            crew.moved(taken, obs, truth, done)
            row["reward"], row["done"] = reward * REWARD_SCALE, done
            rows.append(row)
            recent += [e for e in ends if e]
            seconds += n * REPEAT
            if plotter:         # knock the reckoning of some boats off, so that only the bearings can explain it
                knocked = np.flatnonzero(rng.random(n // 2) < 0.01)
                crew.reckoning.position[knocked] += rng.normal(0, 200, (len(knocked), 2)).astype(np.float32)

        after = crew.memory
        last = crew.decide(crew.features(obs, crew.plot), critic_view(truth, fleet.chart))[1].cpu().numpy()
        crew.memory = after
        batch = {k: np.stack([r[k] for r in rows]).astype(np.float32) for k in rows[0]}
        batch["advantage"] = advantages(batch["reward"], batch["value"], last, batch["done"])
        batch = {k: torch.as_tensor(x, device=device) for k, x in batch.items()}
        kl = learn_helm(helm, helm_optimizer, batch, memory, args, rng)
        if plotter:
            plot_optimizer.param_groups[0]["lr"] = 5e-4 * max(0.1, 1 - (time.time() - began) / limit)
            replay = (replay + [(batch, plot_memory)])[-16:]
            learn_plot(plotter, plot_optimizer, replay, args, rng)

        iteration, elapsed, recent = iteration + 1, time.time() - began, recent[-300:]
        if iteration % 5 == 0 or iteration < 3:
            row = dict(kind="train", iteration=iteration, minutes=round(elapsed / 60, 2), sailed_s=seconds, kl=round(kl, 4))
            if recent:
                row.update(summary(recent))
            if plotter:
                row["plot_error_m"] = float(np.median(errors))
            note(row)
        if elapsed > next_test or elapsed >= limit:
            next_test += args.eval_every * 60
            passages = args.passages if elapsed >= limit else 200
            result = evaluate(helm, plotter, args.agent, args.level, args.jobs, device, passages)
            note(dict(kind="test", minutes=round(elapsed / 60, 2), sailed_s=seconds, **result))
            torch.save(dict(net=helm.state_dict(), loc=plotter.state_dict() if plotter else None,
                            args=vars(args), dims=dims), f"{args.out}.pt")
    fleet.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "test", "baselines"])
    p.add_argument("--agent", default="plot", choices=["gps", "plot", "plain"])
    p.add_argument("--level", default="place", choices=list(LEVELS))
    p.add_argument("--also", nargs="*", default=[], choices=list(LEVELS), help="test: other levels to try it on")
    p.add_argument("--out", default="runs/rl/agent", help="the log goes to OUT.jsonl and the agent to OUT.pt")
    p.add_argument("--minutes", type=float, default=50, help="how long to train")
    p.add_argument("--passages", type=int, default=400, help="how many to test on, in hundreds")
    p.add_argument("--eval-every", type=float, default=10, help="minutes between tests while training")
    p.add_argument("--envs", type=int, default=120, help="boats at once")
    p.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for the boats")
    p.add_argument("--threads", type=int, default=8, help="torch threads")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--horizon", type=int, default=64, help="decisions between updates")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--entropy", type=float, default=0.002)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.passages < 100 or args.passages % 100:
        p.error("--passages must be a multiple of 100")
    {"train": train, "test": test, "baselines": baselines}[args.command](args)


if __name__ == "__main__":
    main()
