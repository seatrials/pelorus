"""Make the sizzle reel: python tools/make_reel.py [--draft] [--only NAME ...]    -> runs/pelorus_reel.mp4

    pip install imageio-ffmpeg

Everything on screen is the simulator's own: its charts, its weather, and its baseline navigators at work.
Each shot is drawn in its own process, then all are joined, with a soundtrack made here.
"""

import argparse
import subprocess
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pelorus import PelorusEnv, view
from pelorus.bridge import PAPER, Bridge
from pelorus.chart import INK, MAGENTA, draw_large
from pelorus.gulf import to_xy
from pelorus.navigators import DeadReckoner, Pilot

FPS, W, H = 24, 1920, 1080
RUNS = Path(__file__).parent.parent / "runs" / "reel"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
WHITE, RED, BLUE = (255, 255, 255), (215, 60, 30), (25, 95, 190)
FACE = "/System/Library/Fonts/Avenir Next.ttc"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FACE, size, index=2 if bold else 5)
    except OSError:
        return ImageFont.load_default(size)


def ease(t, a, b):
    """0 before a, 1 after b, smooth between."""
    s = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return float(s * s * (3 - 2 * s))


def writing(img, text, xy, size, alpha=1.0, bold=False, anchor="ls", fill=WHITE):
    """Text with a soft shadow, faded by alpha."""
    if alpha <= 0:
        return img
    layer = Image.new("L", img.size, 0)
    ImageDraw.Draw(layer).multiline_text(xy, text, font=font(size, bold), fill=255, anchor=anchor, spacing=size // 3)
    box = layer.getbbox()
    if box is None:
        return img
    box = (max(box[0] - 40, 0), max(box[1] - 40, 0), min(box[2] + 40, img.width), min(box[3] + 40, img.height))
    ink = layer.crop(box)
    part = img.crop(box)
    if fill == WHITE:
        part.paste((0, 0, 0), None, ink.filter(ImageFilter.GaussianBlur(12)).point(lambda v: int(min(v * 1.3, 255) * 0.6 * alpha)))
    part.paste(fill, None, ink.point(lambda v: int(v * alpha)))
    img.paste(part, box[:2])
    return img


def caption(img, t, a, b, text, sub=None):
    """Lower left, from a to b seconds."""
    k = ease(t, a, a + 0.4) * (1 - ease(t, b - 0.35, b))
    writing(img, text, (90, H - (150 if sub else 100) - 95 * text.count("\n")), 62, k, bold=True)
    if sub:
        writing(img, sub, (92, H - 88), 36, k)
    return img


def glow(frame, strength=1.0):
    """Bloom round the lights at night: any pixel far brighter than its surroundings."""
    im = Image.fromarray(frame)
    a = frame.astype(np.float32)
    hot = np.where(a.max(-1, keepdims=True) > 170, a, 0)
    if not hot.any():
        return im
    hot = Image.fromarray(hot.astype(np.uint8))
    halo = sum(np.asarray(hot.filter(ImageFilter.GaussianBlur(r)), np.float32) * g for r, g in ((3, 3.0), (12, 9.0)))
    return Image.fromarray(np.clip(a + strength * halo, 0, 255).astype(np.uint8))


class Film:
    """Frames in, one mp4 out; fades from and to black."""

    def __init__(self, name, seconds, fade_in=0.35, fade_out=0.35):
        self.n, self.fades = round(seconds * FPS), (fade_in, fade_out)
        self.scale = (W, H) if not Film.draft else (W // 2, H // 2)
        self.path = RUNS / f"{name}.mp4"
        self.pipe = subprocess.Popen(
            [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % self.scale,
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
             str(self.path)], stdin=subprocess.PIPE)

    draft = False

    def times(self):
        return ((k, k / FPS) for k in range(self.n))

    def add(self, img, t):
        end = self.n / FPS
        k = ease(t, -0.02, self.fades[0]) * (1 - ease(t, end - self.fades[1] - 1 / FPS, end - 1 / FPS))
        if k < 0.999:
            img = Image.fromarray((np.asarray(img) * k).astype(np.uint8))
        self.pipe.stdin.write((img.resize(self.scale) if Film.draft else img).tobytes())

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")


def shoot(env, x, y, look, t=0.0, eye=2.2, fov=70, dt=0.0, sea=(0, 0, 0)):
    size = (H, W) if not Film.draft else (H // 2, W // 2)
    f = view.render(env.world, x, y, look, env.weather, t, dt, size, np.radians(fov), sea, (0, 0), eye)
    return np.asarray(Image.fromarray(f).resize((W, H))) if Film.draft else f


def flight(film, place, weather, lat, lon, course, eye, speed, turn=0.0, seed=1, look=None, visibility=60000.0):
    """The camera glides over the water; yields each frame's time and picture."""
    env = PelorusEnv(place=place, weather=weather, wind_speed=6)
    env.reset(seed=seed)
    w = env.weather
    w.conditions = w.conditions.replace(visibility=visibility)
    w.shelter = 1.0
    x, y = to_xy(lat, lon)
    x, y, a = x - env.world.x0, y - env.world.y0, np.radians(course)
    for _, t in film.times():
        px, py = x + speed * t * np.sin(a), y + speed * t * np.cos(a)
        w.wind.follow(px, py)
        w.advance(1 / FPS)
        yield t, Image.fromarray(shoot(env, px, py, np.radians((course if look is None else look) + turn * t), t, eye))


# ------------------------------------------------------------------------------------------- the shots
def title(film):
    for t, im in flight(film, "captain_passage", "golden", 48.7855, -123.345, 246, 95, 24, turn=-0.8):
        writing(im, "pelorus", (W // 2, 890), 190, ease(t, 0.8, 1.8), bold=True, anchor="ms")
        writing(im, "Find your way by stopwatch, compass and chart", (W // 2, 975), 46, ease(t, 1.9, 2.8), anchor="ms")
        yield t, im


def narrows(film):
    for t, im in flight(film, "sansum_narrows", "clear", 48.786, -123.5575, 345, 38, 30):
        yield t, caption(im, t, 0.3, 4.0, "The Gulf Islands, British Columbia", "Real hills, depths, lights and tidal streams")


def morning(film):
    for t, im in flight(film, "sansum_narrows", "morning", 48.765, -123.565, 20, 115, 30, turn=0.8):
        yield t, caption(im, t, 0.3, 3.4, "No GPS. No speed readout.")


def helm(film):
    """The pilot at work in Active Pass, six times real time, with what it has to go on."""
    env = PelorusEnv(place="active_pass", weather="golden", wind_speed=6, obs_mode="sightings", dt=0.25)
    obs, _ = env.reset(seed=3)
    pilot = Pilot().reset(obs)
    for _ in range(100):
        obs = env.step(pilot.act(obs))[0]
    look, sea = env.boat.heading, np.zeros(3)
    inset = 520
    chart = draw_large(env.world, env.passage, inset)
    k = inset / env.world.size
    plotted, fade = [], np.zeros(len(env.world.marks))
    for _, t in film.times():
        obs = env.step(pilot.act(obs))[0]
        b = env.boat
        look += 0.06 * float(view.wrap(b.heading - look))
        sea += 0.15 * (0.6 * np.array(env._sea) - sea)
        fov = np.radians(70)
        im = Image.fromarray(shoot(env, b.x, b.y, look, env.t, 2.2, 70, sea=sea))
        d = ImageDraw.Draw(im)
        # name the marks that can be made out
        seen, bearing = view.sight(env.world, b.x, b.y, look, env.weather, env.t, env.dt, fov)
        fade += 0.15 * (seen - fade)
        for m, f, brg in zip(env.world.marks, fade, bearing):
            off = float(view.wrap(brg - look))
            if f < 0.05 or abs(off) > fov / 2:
                continue
            px = W / 2 + off / (fov / W)
            top = 0.65 * H - m.top / max(np.hypot(m.x - b.x, m.y - b.y), 1) / (fov / W)
            up = 330 if m.kind == "summit" else 250
            if t > 3.6:
                d.line([px, up + 14, px, max(top - 10, up + 20)], fill=WHITE, width=2)
                magnetic = np.degrees(brg - env.world.variation) % 360
                writing(im, f"{m.name}\n{magnetic:03.0f}°", (px, up - 34), 28, f * ease(t, 3.6, 4.2), anchor="ms")
        # instruments
        plotted.append(tuple(pilot.state[:2]))
        k1, k2, k3 = ease(t, 0.5, 1.0), ease(t, 1.2, 1.7), ease(t, 1.9, 2.4)
        panel = Image.new("RGB", (300, inset), PAPER)
        p = ImageDraw.Draw(panel)
        Bridge._card(p, 150, 150, 118, env.compass, env.pelorus, font(17))
        p.text((150, 312), f"{np.degrees(env.compass) % 360:03.0f}°", font=font(46, True), fill=INK, anchor="mm")
        p.text((150, 350), "compass", font=font(22), fill=(120, 90, 40), anchor="mm")
        s = env.stopwatch
        p.text((150, 430), f"{int(s // 60):02d}:{int(s % 60):02d}", font=font(58, True), fill=INK, anchor="mm")
        p.text((150, 478), "stopwatch", font=font(22), fill=(120, 90, 40), anchor="mm")
        plan = chart.copy()
        c = ImageDraw.Draw(plan)
        pts = [(u * k, inset - v * k) for u, v in plotted]
        if len(pts) > 1:
            c.line(pts, fill=BLUE, width=4)
        u, v = pts[-1]
        for m, f in zip(env.world.marks, fade):
            if f > 0.3 and t > 3.6:
                c.line([m.x * k, inset - m.y * k, u, v], fill=MAGENTA, width=2)
        c.ellipse([u - 7, v - 7, u + 7, v + 7], fill=BLUE, outline=WHITE, width=2)
        x0, y0 = W - inset - 40, H - inset - 40
        for part, x, a in ((panel.crop((0, 385, 300, inset)), x0 - 320, k1), (panel.crop((0, 0, 300, 375)), x0 - 320, k2),
                           (plan, x0, k3)):
            y = y0 + (385 if part.height == inset - 385 else 0)
            if a > 0:
                im.paste(part, (x, y), Image.new("L", part.size, int(255 * a)))
        caption(im, t, 0.4, 3.5, "A stopwatch. A compass.\nA chart.")
        caption(im, t, 3.8, 7.4, "Find a mark.\nTake its bearing.")
        caption(im, t, 7.7, 11.4, "Work out where you are.", "Shown at 6x speed")
        yield t, im


def duel(film):
    """One passage, two navigators, from the same seed: with and without looking out."""
    runs = []
    for who in (DeadReckoner, Pilot):
        env = PelorusEnv(weather="clear", obs_mode="sightings")
        obs, info = env.reset(seed=DUEL)
        nav, truth, plot, done = who().reset(obs), [], [], False
        while not done:
            action = nav.act(obs)
            truth.append(info["truth"]["position"])
            plot.append(tuple(nav.state[:2]))
            obs, _, a, b, info = env.step(action)
            done = a or b
        truth.append(info["truth"]["position"])
        plot.append(plot[-1])
        runs.append((np.array(truth), np.array(plot), info["outcome"]))
    PX = 1800                                               # drawn large, then cropped to where they go
    chart = draw_large(env.world, env.passage, PX)
    k = PX / env.world.size
    tracks = np.concatenate([r[0] for r in runs]) * [k, -k] + [0, PX]
    left, up = np.clip((tracks.min(0) + tracks.max(0)) / 2 - 450, 0, PX - 900).astype(int)
    longest, run = max(len(r[0]) for r in runs), film.n / FPS - 4.2
    names = ("Compass and stopwatch only", "Taking bearings as well")
    for _, t in film.times():
        im = Image.new("RGB", (W, H), (18, 26, 36))
        at = np.clip((t - 1.0) / run, 0, 1) * (longest - 1)
        for side, (truth, plot, outcome) in enumerate(runs):
            page = chart.copy()
            d = ImageDraw.Draw(page)
            n = int(min(at, len(truth) - 1)) + 1
            for path, colour in ((plot, BLUE), (truth, RED)):
                pts = [(u * k, PX - v * k) for u, v in path[:n]]
                if len(pts) > 1:
                    d.line(pts, fill=colour, width=7, joint="curve")
                u, v = pts[-1]
                d.ellipse([u - 12, v - 12, u + 12, v + 12], fill=colour, outline=WHITE, width=2)
            x = 40 + side * 940
            im.paste(page.crop((left, up, left + 900, up + 900)), (x, 140))
            writing(im, names[side], (x, 105), 48, 1, bold=True)
            if n == len(truth):
                good = outcome == "arrived"
                writing(im, outcome.capitalize(), (x + 900, 105), 48, 1, bold=True, anchor="rs",
                        fill=(110, 220, 140) if good else (255, 120, 90))
        d = ImageDraw.Draw(im)
        d.line([40, 1061, 90, 1061], fill=RED, width=6)
        d.text((104, 1061), "where the boat really is", font=font(28), fill=WHITE, anchor="lm")
        d.line([480, 1061, 530, 1061], fill=(90, 150, 235), width=6)
        d.text((544, 1061), "where the navigator thinks it is", font=font(28), fill=WHITE, anchor="lm")
        yield t, im


DAYS = (("golden", "Golden hour"), ("hazy", "Haze"), ("overcast", "Overcast"), ("rain", "Rain"), ("squall", "Squall"),
        ("fog", "Fog"), ("dusk", "Dusk"))


def days(film):
    """One boat, one bay, seven days."""
    each = film.n // len(DAYS)
    for i, (weather, name) in enumerate(DAYS):
        env = PelorusEnv(place="active_pass", weather=weather, wind_from=315)
        env.reset(seed=3)
        w, b, sea = env.weather, env.boat, np.zeros(3)
        x, y, look = b.x, b.y, b.heading + np.radians(30)
        for j in range(each):
            t = (i * each + j) / FPS
            w.advance(1 / FPS)
            x, y = x + 9 / FPS * np.sin(b.heading), y + 9 / FPS * np.cos(b.heading)
            sea += 0.3 * (np.array(w.sea_at(x, y)) - sea)
            im = glow(shoot(env, x, y, look, j / FPS, 2.2, 60, 1 / FPS, sea), 1.0 if weather == "dusk" else 0.0)
            writing(im, name, (90, H - 100), 62, 1, bold=True)
            if i < 3:
                writing(im, "The same weather model as sailrl", (92, H - 48), 32, ease(t, 0.4, 0.9))
            yield t, im
    for j in range(each * len(DAYS), film.n):
        yield j / FPS, im


def night(film):
    """Captain Passage in the dark, in real time: the lights keep their charted rhythm."""
    env = PelorusEnv(place="captain_passage", weather="night", wind_speed=4, obs_mode="sightings")
    env.reset(seed=3)
    w = env.weather
    x, y = to_xy(48.8234, -123.4050)
    x, y, a = x - env.world.x0, y - env.world.y0, np.radians(330)
    fov = np.radians(60)
    known = np.zeros(len(env.world.marks))
    for _, t in film.times():
        px, py = x + 5 * t * np.sin(a), y + 5 * t * np.cos(a)
        w.advance(1 / FPS)
        frame = shoot(env, px, py, a, t, 2.2, 60, 1 / FPS)
        im = glow((255 * (frame / 255) ** 0.62).astype(np.uint8))        # eyes used to the dark
        seen, bearing = view.sight(env.world, px, py, a, w, t, 1 / FPS, fov)
        for i, (m, s, brg) in enumerate(zip(env.world.marks, seen, bearing)):
            known[i] = min(1, known[i] + 0.1) if s or known[i] else 0     # named from its first flash on
            if known[i]:
                u = W / 2 + float(view.wrap(brg - a)) / (fov / W)
                name = m.name.split(" light")[0]
                writing(im, f"{name}\n{m.characteristic()}", (u, 0.65 * H - 130), 28, 0.85 * known[i], anchor="ms")
        yield t, caption(im, t, 0.4, film.n / FPS - 0.2, "At night, count the flashes.",
                         "Real lights, with their charted rhythm. Real time")


def islands(film):
    """Procedural charts, one after another."""
    n = 12
    charts = []
    for seed in range(n):
        env = PelorusEnv(area="procedural", obs_mode="sightings")
        env.reset(seed=100 + seed)
        charts.append(draw_large(env.world, env.passage, 600))
    for _, t in film.times():
        im = Image.new("RGB", (W, H), (18, 26, 36))
        now = min(int(max(t - 0.2, 0) / 0.38), n - 1)
        for slot in range(3):
            i = now - (now - slot) % 3
            if i >= 0:
                im.paste(charts[i], (30 + slot * 630, 150))
        writing(im, "Or new islands every episode.", (W // 2, 900), 62, ease(t, 0.3, 0.8), bold=True, anchor="ms")
        writing(im, "Procedural generation, with the same weather and the same boat", (W // 2, 965), 36, ease(t, 0.8, 1.3), anchor="ms")
        yield t, im


def close(film):
    for t, im in flight(film, "active_pass", "golden", 48.8875, -123.286, 215, 85, 26, turn=1.0):
        writing(im, "No agent has learned to do this from the view alone. Yet.", (W // 2, 890), 54,
                ease(t, 0.5, 1.3) * (1 - ease(t, 3.2, 3.7)), anchor="ms")
        writing(im, "pelorus", (W // 2, 890), 190, ease(t, 3.9, 4.6), bold=True, anchor="ms")
        writing(im, "sailrl   ·   onedesign   ·   pelorus", (W // 2, 975), 40, ease(t, 4.5, 5.1), anchor="ms")
        yield t, im


DUEL = 11
SHOTS = {"title": (title, 6.5), "narrows": (narrows, 4.3), "morning": (morning, 3.7), "helm": (helm, 11.7),
         "duel": (duel, 13.0), "days": (days, 9.625), "night": (night, 7.5), "islands": (islands, 5.6), "close": (close, 8.0)}


def make(job):
    name, Film.draft = job
    fn, seconds = SHOTS[name]
    film = Film(name, seconds, 0.8 if name == "title" else 0.3, 1.2 if name == "close" else 0.3)
    for t, im in fn(film):
        film.add(im, t)
    film.close()
    return name


# ------------------------------------------------------------------------------------------- the sound
def music(seconds, path, rate=44100):
    """Slow chords, a plucked line and the sea, all made from sine waves and noise."""
    n = int(seconds * rate)
    out = np.zeros((n, 2))
    rng = np.random.default_rng(0)
    beat = 60 / 84
    chords = [(50, 57, 62, 66), (47, 54, 59, 62), (43, 50, 59, 62), (45, 52, 57, 64)]     # D, Bm, G, A
    hz = lambda note: 440 * 2 ** ((note - 69) / 12)

    def put(sound, at, gain, pan):
        i = int(at * rate)
        sound = sound[:max(n - i, 0)]
        out[i:i + len(sound), 0] += gain * np.cos(pan * np.pi / 2) * sound
        out[i:i + len(sound), 1] += gain * np.sin(pan * np.pi / 2) * sound
    bar = 4 * beat
    for b in range(int(seconds / bar) + 1):
        notes = chords[b % 4]
        t = np.arange(int(1.25 * bar * rate)) / rate
        env = np.clip(t / 0.9, 0, 1) * np.clip((1.25 * bar - t) / 0.9, 0, 1)
        for q, note in enumerate(notes):
            tone = sum(np.sin(2 * np.pi * hz(note) * h * (1 + d) * t) / h**2 for h in (1, 2, 3) for d in (-0.0015, 0.0015))
            put(tone * env, b * bar, 0.045, 0.25 + 0.17 * q)
        t = np.arange(int(1.6 * rate)) / rate
        if b >= 2:
            for e in range(8):
                note = notes[(0, 2, 1, 3, 2, 3, 1, 2)[e]] + 12
                pluck = np.sin(2 * np.pi * hz(note) * t) + 0.4 * np.sin(4 * np.pi * hz(note) * t) * np.exp(-6 * t)
                put(pluck * np.exp(-3.2 * t) * np.clip(t / 0.004, 0, 1), b * bar + e * beat / 2, 0.06, 0.3 + 0.4 * (e % 2))
        if b >= 4:
            for e in (0, 2):
                t2 = t[:int(0.5 * rate)]
                put(np.sin(2 * np.pi * (45 * t2 + 5 * (1 - np.exp(-t2 * 30)))) * np.exp(-8 * t2), b * bar + e * beat, 0.22, 0.5)
    spectrum = np.fft.rfft(rng.normal(size=(n, 2)), axis=0)
    f = np.fft.rfftfreq(n, 1 / rate)[:, None]
    sea = np.fft.irfft(spectrum * (f > 60) / (1 + (f / 350) ** 2), n, axis=0)
    swell = 0.6 + 0.4 * np.sin(2 * np.pi * np.arange(n) / rate / 6.5)[:, None]
    out += 0.035 * sea / sea.std() * swell
    t = np.arange(n) / rate
    out *= (np.clip(t / 1.5, 0, 1) * np.clip((seconds - t) / 2.5, 0, 1))[:, None]
    out = np.tanh(1.1 * out / np.abs(out).max()) * 0.8
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((out * 32767).astype("<i2").tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", action="store_true", help="half size, quick")
    p.add_argument("--only", nargs="+", choices=SHOTS, help="redraw these shots, then join all")
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in pool.map(make, [(name, args.draft) for name in args.only or SHOTS]):
            print("drew", name, flush=True)
    (RUNS / "list.txt").write_text("".join(f"file '{name}.mp4'\n" for name in SHOTS))
    seconds = sum(round(s * FPS) for _, s in SHOTS.values()) / FPS
    music(seconds, RUNS / "music.wav")
    out = RUNS.parent / "pelorus_reel.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-i", str(RUNS / "list.txt"), "-i", str(RUNS / "music.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out}: {seconds:.0f} s, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
