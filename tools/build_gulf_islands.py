"""Build pelorus/data/gulf_islands.npz from open data. Only needed to change the area or refresh it.

    python -m venv /tmp/data && /tmp/data/bin/pip install numpy scipy rasterio netCDF4 pygeomag
    /tmp/data/bin/python tools/build_gulf_islands.py --work DIR      # needs pdftotext (poppler)

Downloads go to DIR and are kept, so a second run is offline. Sources, licences and the
approximations made here are described in docs/data.md. NOT FOR NAVIGATION.
"""

import argparse
import datetime
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

WEST, SOUTH, EAST, NORTH = -123.74, 48.61, -123.01, 49.04
LAT0, LON0 = SOUTH, WEST                        # the local origin; metres east and north of it
M_LAT = 111_200.0
M_LON = 111_320.0 * np.cos(np.radians(0.5 * (SOUTH + NORTH)))
CELL = 20.0                                     # m, terrain
FLOW_CELL = 400.0                               # m, currents
TIDE_DAY = "2024-06-05"                         # a day of large tides (new moon on the 6th)

COPERNICUS = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/"
NCEI = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_all/ImageServer/exportImage"
LIGHTS = "https://www.notmar.gc.ca/publications/list-lights/pac/pacvolumee.pdf"
ERDDAP = "https://salishsea.eos.ubc.ca/erddap/griddap/"


def fetch(url, path):
    if not path.exists():
        print("fetching", path.name)
        req = urllib.request.Request(url, headers={"User-Agent": "pelorus-data-build/0.1"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        path.write_bytes(data)
    return path


def to_xy(lat, lon):
    return (np.asarray(lon) - LON0) * M_LON, (np.asarray(lat) - LAT0) * M_LAT


def grid(cell):
    nx, ny = int((EAST - WEST) * M_LON / cell), int((NORTH - SOUTH) * M_LAT / cell)
    x, y = (np.arange(nx) + 0.5) * cell, (np.arange(ny) + 0.5) * cell
    return x, y, LON0 + x / M_LON, LAT0 + y / M_LAT


# ---------------------------------------------------------------- land and depth
def copernicus(work, lon, lat):
    """Surface height and water mask on the grid (Copernicus GLO-30, 1 arc-second)."""
    import rasterio
    from rasterio.windows import from_bounds
    from scipy.ndimage import map_coordinates

    height, water = np.zeros((len(lat), len(lon)), np.float32), np.zeros((len(lat), len(lon)), np.uint8)
    for la in (48, 49):
        name = f"Copernicus_DSM_COG_10_N{la}_00_W124_00"
        rows = np.nonzero((lat >= la) & (lat < la + 1))[0]
        for kind, url, out, order in (("dem", f"{name}_DEM/{name}_DEM.tif", height, 1),
                                      ("wbm", f"{name}_DEM/AUXFILES/{name}_WBM.tif", water, 0)):
            path = work / f"{kind}_{la}_124.npz"
            if not path.exists():
                with rasterio.open(COPERNICUS + url) as d:
                    b = d.bounds
                    win = from_bounds(WEST - 0.01, max(SOUTH - 0.01, b.bottom), EAST + 0.01, min(NORTH + 0.01, b.top),
                                      d.transform).round_offsets().round_lengths()
                    np.savez(path, a=d.read(1, window=win), t=np.array(d.window_transform(win))[:6])
            z = np.load(path)
            a, t = z["a"], z["t"]
            r = (lat[rows] - t[5]) / t[4] - 0.5
            c = (lon - t[2]) / t[0] - 0.5
            rr, cc = np.meshgrid(r, c, indexing="ij")
            out[rows] = map_coordinates(a, [rr, cc], order=order, mode="nearest")
    return height, water == 1                                   # 1 = ocean


def soundings(work, lon, lat):
    """Depth below mean sea level, m, negative down (NCEI British Columbia, 3 arc-second)."""
    import rasterio
    from scipy.ndimage import map_coordinates
    box = (-123.78, 48.58, -122.97, 49.07)
    query = dict(bbox=",".join(map(str, box)), bboxSR=4326, imageSR=4326, size="972,588", format="tiff",
                 pixelType="F32", interpolation="RSP_BilinearInterpolation", f="image",
                 mosaicRule=json.dumps(dict(mosaicMethod="esriMosaicLockRaster", lockRasterIds=[182])))
    with rasterio.open(fetch(f"{NCEI}?{urllib.parse.urlencode(query)}", work / "bc3.tif")) as d:
        a, t = d.read(1), d.transform
    rr, cc = np.meshgrid((lat - t.f) / t.e - 0.5, (lon - t.c) / t.a - 0.5, indexing="ij")
    return map_coordinates(a, [rr, cc], order=1, mode="nearest")


def merge(surface, ocean, depth):
    """One height field. The coast is Copernicus's (30 m); the 90 m soundings are fitted inside it."""
    from scipy.ndimage import distance_transform_edt
    off = distance_transform_edt(ocean) * CELL                  # m from the shore
    h = np.where(ocean, np.minimum(depth, -0.5), np.maximum(surface, 0.5))
    wrong = ocean & (depth > -1.0)                              # the sounding grid thinks this is land
    near = wrong & (off < 120)
    h[near] = -0.06 * off[near]                                 # its coarse coast: shelve gently instead
    return h.astype(np.float32)                                 # further out: a reef, left at -0.5


# ---------------------------------------------------------------- lights and buoys
ENTRY = re.compile(r"^(\d{1,3}(?:\.\d+)?)\s{2,}(\S.*)$")
LIGHT = re.compile(r"\s((?:VQ|IQ|Q|Fl|LFl|Iso|Oc|Mo|F|Al)(?:\s?\([\d+A-Z]+\))?(?:\s?\+\s?LFl)?)\s+([WRGY])\s+(\d+(?:\.\d+)?s|\S+)"
                   r"\s+(\S+)\s+(\S+)")
LAT, LON = re.compile(r"(?<!\d)(4[89]) (\d\d) (\d\d(?:\.\d+)?)"), re.compile(r"(12[34]) (\d\d) (\d\d(?:\.\d+)?)")


def _number(s):
    try:
        return float(s)
    except ValueError:
        return None


def aids(work):
    """The lights and lit buoys in the area, from the Canadian Coast Guard's List of Lights."""
    text = work / "pac.txt"
    if not text.exists():
        subprocess.run(["pdftotext", "-layout", fetch(LIGHTS, work / "pac.pdf"), text], check=True)
    blocks, block = [], None
    for line in text.read_text(errors="replace").splitlines():
        m = ENTRY.match(line)
        if m and LIGHT.search(line):
            block = [line]
            blocks.append(block)
        elif block is not None:
            if "Edition" in line or "List of Lights" in line:
                block = None
            else:
                block.append(line)
    out = []
    for b in blocks:
        first, body = b[0], "\n".join(b)
        la, lo = LAT.search(body), LON.search(body)
        if not (la and lo):
            continue
        lat = int(la[1]) + int(la[2]) / 60 + float(la[3]) / 3600
        lon = -(int(lo[1]) + int(lo[2]) / 60 + float(lo[3]) / 3600)
        if not (SOUTH < lat < NORTH and WEST < lon < EAST):
            continue
        m = LIGHT.search(first)
        parts = re.split(r"\s{2,}", first)
        x0 = first.index(parts[1])                              # the name column
        x1 = first.index(parts[2], x0 + len(parts[1])) if len(parts) > 2 else m.start()
        x1 = min(x1, m.start())
        name = [first[x0:x1].strip()]
        for line in b[1:4]:
            cell = re.split(r"\s{2,}", line[x0:].rstrip())[0] if not line[max(x0 - 1, 0):x0].strip() else ""
            if not line[x0:x0 + 1].strip() or not re.match(r"[A-Za-z0-9]", cell) or LAT.search(cell):
                break
            name.append(cell)
        tail = first[m.end():]
        d0 = m.end() + len(tail) - len(tail.lstrip())           # the description column
        rem = re.search(r"\s{2,}\S", first[d0:])
        d1 = d0 + rem.start() + 2 if rem else len(first)
        description = " ".join(line[max(d0 - 3, 0):d1 + 1].strip() for line in b[:5] if len(line) > d0 - 3)
        if "Private aid" in body and re.match(r"^[. …]*$", description):
            continue
        out.append(dict(number=parts[0], name=" ".join(name), lat=lat, lon=lon, code=m[1].replace(" ", ""),
                        colour=m[2], period=_number(m[3].rstrip("s")), focal=_number(m[4]), range=_number(m[5]),
                        description=re.sub(r"\s+", " ", description).strip()))
    return out


# ---------------------------------------------------------------- tidal streams
def currents(work):
    """Hourly surface currents over one tidal day, east and north, m/s [t, y, x] (SalishSeaCast)."""
    import netCDF4
    from scipy.interpolate import griddata
    from scipy.spatial import cKDTree
    rows, cols = (300, 455), (155, 335)
    box = f"[{rows[0]}:1:{rows[1]}][{cols[0]}:1:{cols[1]}]"
    after = (datetime.date.fromisoformat(TIDE_DAY) + datetime.timedelta(1)).isoformat()
    when = f"[({TIDE_DAY}T00:30:00Z):1:({after}T00:30:00Z)][0:1:0]"
    parts = {}
    for c, dataset in (("u", "ubcSSg3DuGridFields1hV21-11"), ("v", "ubcSSg3DvGridFields1hV21-11")):
        q = urllib.parse.quote(f"{c}Velocity{when}{box}", safe="")
        with netCDF4.Dataset(fetch(f"{ERDDAP}{dataset}.nc?{q}", work / f"{c}.nc")) as d:
            parts[c] = np.ma.filled(d[f"{c}Velocity"][:, 0].astype(float), np.nan)
    q = urllib.parse.quote("longitude,latitude,bathymetry", safe=",")
    raw = fetch(f"{ERDDAP}ubcSSnBathymetryV21-08.csv?{q}", work / "ssc_grid.csv")
    g = np.genfromtxt(raw, delimiter=",", skip_header=2).reshape(898, 398, 5)
    g = g[rows[0]:rows[1] + 1, cols[0]:cols[1] + 1]
    gx, gy = to_xy(g[..., 3], g[..., 2])
    # u and v live on the faces of each cell: average to its centre, land (NaN or 0) counting as still
    u, v = np.nan_to_num(parts["u"]), np.nan_to_num(parts["v"])
    u[:, :, 1:] = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    v[:, 1:] = 0.5 * (v[:, 1:] + v[:, :-1])
    a = np.arctan2(np.gradient(gy, axis=1), np.gradient(gx, axis=1))        # the model grid is turned
    east, north = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
    wet = np.isfinite(g[..., 4])
    x, y, _, _ = grid(FLOW_CELL)
    X, Y = np.meshgrid(x, y)
    pts = np.c_[gx[wet], gy[wet]]
    _, near = cKDTree(pts).query(np.c_[X.ravel(), Y.ravel()])   # inlets the model leaves out: nearest water
    out = np.empty((2, len(u), len(y), len(x)), np.float32)
    for k in range(len(u)):
        for n, f in enumerate((east[k], north[k])):
            z = griddata(pts, f[wet], (X, Y), method="linear")
            out[n, k] = np.where(np.isfinite(z), z, f[wet][near].reshape(X.shape))
    return out


def variation():
    """Magnetic variation in the middle of the area, degrees east (World Magnetic Model 2025)."""
    from pygeomag import GeoMag
    model = GeoMag(coefficients_file="wmm/WMM_2025.COF")
    return float(model.calculate(glat=(SOUTH + NORTH) / 2, glon=(WEST + EAST) / 2, alt=0, time=2027.0).d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "pelorus/data/gulf_islands.npz")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    x, y, lon, lat = grid(CELL)
    surface, ocean = copernicus(args.work, lon, lat)
    h = merge(surface, ocean, soundings(args.work, lon, lat))
    marks = aids(args.work)
    for m in marks:
        mx, my = to_xy(m["lat"], m["lon"])
        m["x"], m["y"] = round(float(mx), 1), round(float(my), 1)
        i, j = int(my / CELL), int(mx / CELL)
        if "buoy" not in m["name"].lower() and h[i, j] < 0.5:   # a beacon stands on something
            h[i, j] = 0.5
    flow = currents(args.work)
    # 0.1 m steps in the shallows, 1 m elsewhere: smaller file, same navigation
    dm = np.where(np.abs(h) < 20, np.round(h * 10), np.round(h) * 10).astype(np.int16)
    keep = ("number", "name", "x", "y", "code", "colour", "period", "focal", "range", "description")
    meta = dict(cell=CELL, flow_cell=FLOW_CELL, west=WEST, south=SOUTH, m_lat=M_LAT, m_lon=M_LON,
                variation_deg=round(variation(), 2), tide_day=TIDE_DAY, marks=[{k: m[k] for k in keep} for m in marks])
    np.savez_compressed(args.out, height_dm=dm, flow_cms=np.round(flow * 100).astype(np.int16), meta=json.dumps(meta))
    speed = np.hypot(*flow)
    print(f"{args.out.name}: {args.out.stat().st_size / 1e6:.1f} MB, terrain {dm.shape}, water {np.mean(dm < 0):.0%}, "
          f"{len(marks)} aids, strongest stream {speed.max():.2f} m/s, variation {meta['variation_deg']}")


if __name__ == "__main__":
    main()
