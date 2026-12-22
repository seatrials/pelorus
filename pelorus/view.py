"""What the eye sees: a view out of the wheelhouse, and the same thing as a list of sightings.

The picture is a cylinder: columns are evenly spaced in bearing, so a column is a relative bearing
wherever it falls in the frame. Light, haze, clouds, water and rain come from sailrl's palette
(`Conditions.palette`), so a day looks as it does from a sailrl cockpit. The Earth is round (with
standard refraction), so far shores and low lights dip below the horizon as they should.
"""

import math

import numpy as np

from .marks import LIGHTS, NMI
from .sailrl_world.waves import whitecap_intensity
from .sailrl_world.weather import KOSCHMIEDER, add_rain, cloud_alpha_shade, cloud_coords, rain_slant, sample_clouds

R_EARTH = 6.371e6 * 7 / 6               # with standard refraction
ACUITY = 3e-3                           # rad, smallest height at which a mark can be told from another
LIGHTING_UP = 0.5                       # deg, sun elevation below which the lights are on
_RANGES = np.concatenate([np.arange(10, 1000, 10.0), np.geomspace(1000, 15000, 200)])

_BEACH, _TREES, _ROCK = np.array([0.72, 0.68, 0.58]), np.array([0.20, 0.31, 0.20]), np.array([0.44, 0.42, 0.38])


def wrap(a):
    """An angle in [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _drop(d):
    return d * d / (2 * R_EARTH)


def _hidden(d, eye):
    """How much of a distant object the sea's own curve hides, in metres of height."""
    return _drop(np.maximum(d - math.sqrt(2 * eye * R_EARTH), 0))


def _terrain_rays(world, x, y, azimuth, eye):
    """Tangent of the elevation of the land along each azimuth, [range, azimuth], sea = -10."""
    azimuth = np.asarray(azimuth)
    px = (x + _RANGES[:, None] * np.sin(azimuth)).astype(np.float32)
    py = (y + _RANGES[:, None] * np.cos(azimuth)).astype(np.float32)
    h = world.height_at(px, py)
    tan = (h - eye - _drop(_RANGES)[:, None]) / _RANGES[:, None]
    return np.where(h > 0, np.clip(tan, -10, 10), -10.0), h, px, py


def light_carries(d, nominal, visibility):
    """Allard's law: whether a light of `nominal` range (nautical miles, defined for a 10-mile
    visibility at 5 % contrast) can be seen at d metres in this visibility (sailrl's, 2 %)."""
    r = np.maximum(nominal, 1e-3) * NMI
    return 2 * np.log(r / d) + 3.0 * r / (10 * NMI) - KOSCHMIEDER * d / visibility > 0


def _lights_on(conditions):
    return conditions.sun_elevation < LIGHTING_UP


def render(world, x, y, look, weather, t=0.0, dt=0.0, size=(64, 256), fov=np.radians(90), sea=(0.0, 0.0, 0.0),
           moving=(0.0, 0.0), eye=2.5):
    """The view towards the true bearing `look`, [H, W, 3] uint8.

    `eye` is its height above still water, `sea` the boat's (heave, slope east, slope north); `moving` its velocity, which slants the rain.
    Lights show if they were lit at any time in the last `dt` seconds.
    """
    H, W = size
    day = weather.conditions
    pal = day.palette()
    extinction = KOSCHMIEDER / max(day.visibility, 20.0)
    eye = max(eye + sea[0], 0.8)
    pitch = fov / W
    az = look + (np.arange(W) + 0.5) * pitch - fov / 2
    dx, dy = np.sin(az), np.cos(az)
    tilt = sea[1] * dx + sea[2] * dy                        # the deck's slope towards each column
    level = 0.65 * H                                        # the row of the horizon on a level deck
    tans = ((level - (np.arange(H) + 0.5)) * pitch)[:, None] + tilt
    haze, light = pal["haze"], pal["light"]

    # ---- sky
    dz = np.sin(np.arctan(tans))
    flat = np.sqrt(1 - dz * dz)
    ddx, ddy = dx * flat, dy * flat
    k = np.sqrt(np.clip(dz / 0.55, 0, 1))[..., None]
    img = haze + (pal["zenith"] - haze) * k
    to_sun = np.clip(ddx * pal["sun"][0] + ddy * pal["sun"][1] + dz * pal["sun"][2], 0, 1)
    img += (pal["glow"] * (0.25 * to_sun**24 + 0.06 * to_sun**4))[..., None] * pal["sun_tint"]
    if pal["night"] > 0.02:
        to_moon = np.clip(ddx * pal["moon"][0] + ddy * pal["moon"][1] + dz * pal["moon"][2], 0, 1)
        img += (pal["night"] * 0.22 * to_moon**64)[..., None] * np.array([0.88, 0.92, 1.0])
    if pal["cloud_cover"] > 0:
        up = np.nonzero(dz > 0)
        u, v = cloud_coords(ddx[up], ddy[up], dz[up], (x, y), pal["cloud_offset"])
        a, shade = cloud_alpha_shade(sample_clouds(u, v), dz[up], pal["cloud_cover"])
        shade = (shade * (0.35 + 0.65 * pal["cloud_darkness"]))[:, None]
        cloud = pal["cloud_lit"] * (1 - shade) + pal["cloud_dark"] * shade
        img[up] += (cloud - img[up]) * a[:, None]

    # ---- sea: where each ray meets the round water
    s = np.maximum(-tans, 0)
    disc = s * s - 2 * eye / R_EARTH
    wet = disc > 0
    sea_d = np.where(wet, R_EARTH * (s - np.sqrt(np.maximum(disc, 0))), np.inf)
    if wet.any():
        img[wet] = _water(sea_d, wet, x, y, dx, dy, eye, weather, pal, haze, extinction, t)

    # ---- land: the first range that reaches each ray, one searchsorted over all columns end to end
    tan, h, px, py = _terrain_rays(world, x, y, az, eye)
    lift = 100.0 * np.arange(W)
    hit = np.searchsorted((np.maximum.accumulate(tan, axis=0) + lift).T.ravel(), (tans + lift).ravel())
    hit = hit.reshape(H, W) - len(_RANGES) * np.arange(W)
    land = hit < len(_RANGES)
    hit = np.minimum(hit, len(_RANGES) - 1)
    land &= _RANGES[hit] <= sea_d
    land_d = np.where(land, _RANGES[hit], np.inf)
    if land.any():
        r, c = np.nonzero(land)
        q = hit[r, c]
        z, gx, gy = h[q, c], px[q, c], py[q, c]
        east, north = (world.height_at(gx + 20, gy) - z) / 20, (world.height_at(gx, gy + 20) - z) / 20
        facing = (pal["sun"][2] - east * pal["sun"][0] - north * pal["sun"][1]) / np.sqrt(1 + east**2 + north**2)
        lit = 0.62 + pal["directional"] * 0.5 * np.clip(facing, -0.4, 1)
        ground = _BEACH + (_TREES - _BEACH) * np.clip((z - 2) / 4, 0, 1)[:, None]
        ground = ground + (_ROCK - ground) * np.clip((z - 250) / 200, 0, 1)[:, None]
        seen = np.exp(-extinction * land_d[r, c])[:, None]
        img[r, c] += (ground * lit[:, None] * light - img[r, c]) * seen     # fades into what is behind it

    # ---- marks, far to near
    for d, m in sorted(((math.hypot(m.x - x, m.y - y), m) for m in world.marks if m.kind != "summit"), key=lambda p: -p[0]):
        off = float(wrap(math.atan2(m.x - x, m.y - y) - look))
        d = max(d, 1.0)
        half = max(m.width / d, pitch) / 2
        c0 = round((off - half + fov / 2) / pitch)
        c1 = max(c0 + 1, round((off + half + fov / 2) / pitch))
        foot = max(m.top - m.height, float(_hidden(d, eye)))
        if c1 <= 0 or c0 >= W or m.top <= foot:
            continue
        c0, c1 = max(c0, 0), min(c1, W)
        horizon = level + tilt[(c0 + c1) // 2] / pitch
        zero = eye + _drop(d)
        r0 = round(horizon - (m.top - zero) / d / pitch)
        r1 = max(r0 + 1, round(horizon - (foot - zero) / d / pitch))
        rows = np.arange(max(r0, 0), min(r1, H))
        if len(rows) == 0:
            continue
        clear = land_d[rows][:, c0:c1] > d - 40
        band = np.minimum((rows - r0) * len(m.bands) // (r1 - r0), len(m.bands) - 1)
        paint = (np.array(m.bands)[band] / 255 * light)[:, None, :]
        patch = img[rows[0]:rows[-1] + 1, c0:c1]
        patch += (paint - patch) * (clear * math.exp(-extinction * d))[..., None]
        if (_lights_on(day) and m.lit(t, dt) and clear[0].any()
                and light_carries(d, m.range, day.visibility)):
            img[max(rows[0] - 1, 0):rows[0] + 1, max(c0 - 1, 0):min(c1 + 1, W)] = np.array(LIGHTS[m.colour]) / 255

    out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if pal["rain"] > 0:
        right = (math.cos(look), -math.sin(look), 0.0)
        slant = rain_slant(weather.wind_at(x, y), right, (0.0, 0.0, 1.0), moving)
        out = add_rain(out, t, pal["rain"], haze, slant=slant)
    return out


def _water(sea_d, wet, x, y, dx, dy, eye, weather, pal, haze, extinction, t):
    """Colour of every wet pixel: calm to rough with the wind on it, wave faces near by, sky glare."""
    r, c = np.nonzero(wet)
    d = sea_d[r, c]
    # the wind on the water, every fourth column (puffs are 30 m and more across)
    rr, cc = np.arange(r.min(), sea_d.shape[0]), np.arange(0, sea_d.shape[1], 4)
    D = np.where(np.isfinite(sea_d[np.ix_(rr, cc)]), sea_d[np.ix_(rr, cc)], 5000.0)
    speed = np.hypot(*weather.wind_at(x + D * dx[cc], y + D * dy[cc]))[r - r.min(), c // 4]
    rough = np.clip((speed - 2.0) / 7.0, 0, 1) ** 0.7                   # sailrl's scale
    colour = pal["water_calm"] + (pal["water_rough"] - pal["water_calm"]) * rough[:, None]
    near = np.nonzero(d < 120)[0]
    if len(near):
        w = weather.waves.components
        big = np.argsort(-w.amplitude * w.k)[:24]                       # the steepest waves carry the shading
        away = np.outer(dx[c[near]], w.kx[big]) + np.outer(dy[c[near]], w.ky[big])
        phase = away * d[near, None] + (w.kx[big] * x + w.ky[big] * y - w.omega[big] * t + w.phase[big])
        away, phase = away.astype(np.float32), phase.astype(np.float32)
        slope = -(w.amplitude[big] * away * np.sin(phase)).sum(1) * weather.shelter
        colour[near] *= (1 + np.clip(1.8 * slope, -0.35, 0.35))[:, None]
        foam = whitecap_intensity(weather.wind.base_speed) * weather.shelter * np.clip((slope - 0.12) / 0.2, 0, 1)
        colour[near] += (0.9 * pal["light"] - colour[near]) * foam[:, None]
    sky = 0.02 + 0.55 * (1 - np.minimum(eye / d, 1)) ** 6 * (1 - 0.45 * rough)       # grazing reflection
    colour = colour + (haze - colour) * sky[:, None]
    sun = pal["sun"]
    if pal["directional"] > 0.05 and 0.02 < sun[2] < 0.45:                          # a low sun's road
        along = np.clip((dx[c] * sun[0] + dy[c] * sun[1]) / math.hypot(sun[0], sun[1]), 0, 1)
        colour = colour + (along**10 * 0.7 * (1 - (sun[2] - 0.05) / 0.4) * pal["directional"])[:, None] * pal["sun_tint"]
    return haze + (colour - haze) * np.exp(-extinction * d)[:, None]


def sight(world, x, y, look, weather, t=0.0, dt=0.0, fov=np.radians(90), eye=2.5):
    """Which marks can be made out, and where. Returns (seen, true bearing), one per mark.

    By day a mark must be big enough, clear of the haze and not behind land; when the lights are on, a
    mark also counts if its light carries through the weather and shows during the last `dt` seconds.
    """
    if not world.marks:
        return np.zeros(0, bool), np.zeros(0)
    day = weather.conditions
    pos = np.array([(m.x, m.y, m.top, m.top - m.height, m.range) for m in world.marks])
    top, foot = pos[:, 2], pos[:, 3]
    ex, ny = pos[:, 0] - x, pos[:, 1] - y
    d, bearing = np.maximum(np.hypot(ex, ny), 1.0), np.arctan2(ex, ny)
    showing = top - np.maximum(foot, _hidden(d, eye))
    tan, *_ = _terrain_rays(world, x, y, bearing, eye)
    tan[_RANGES[:, None] > d - 40] = -10
    clear = tan.max(axis=0) < (top - eye - _drop(d)) / d
    contrast = np.exp(-KOSCHMIEDER * d / day.visibility)
    able = (showing / d > ACUITY) & (contrast > 0.05) & (day.palette()["light"].mean() > 0.2)
    if _lights_on(day):
        able |= np.array([m.lit(t, dt) for m in world.marks]) & light_carries(d, pos[:, 4], day.visibility)
    return able & clear & (showing > 0) & (np.abs(wrap(bearing - look)) <= fov / 2), bearing
