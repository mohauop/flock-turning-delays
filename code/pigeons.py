"""Read the public pigeon GPS files and keep them in one compact file.

D1: Nagy et al., Nature 464, 890 (2010)      15 flights,  5 readings a second
D2: Nagy et al., PNAS 110, 13049 (2013)      15 flights, 10 readings a second
Both come from https://coordinatedflock.elte.hu/

    python pigeons.py <unpacked D1 folder> <unpacked D2 folder> <output .npz>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def read_bird(path):
    """One bird's track: time in centiseconds, x, y, vx, vy, and 1 where the GPS really gave a fix."""
    a = np.loadtxt(path, comments="#", usecols=(0, 1, 2, 4, 5, 10), encoding="latin-1")
    return path, a


def flights(root):
    """{flight name: {bird name: file}} for either data set."""
    out = {}
    for folder, _, files in os.walk(root):
        for f in files:
            flight, _, bird = os.path.splitext(f)[0].partition("_")
            if flight != os.path.basename(folder):          # skips the readme files
                continue
            out.setdefault(flight, {})[bird.lstrip("p")] = os.path.join(folder, f)
    return out


def flying(x, y, dt):
    """The paper's rule: a bird has landed if it moved less than 50 m both 10 s before and 10 s after."""
    k = int(round(10 / dt))
    n = len(x)
    before = np.full(n, np.nan)
    after = np.full(n, np.nan)
    before[k:] = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k])
    after[:-k] = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k])
    still = (np.nan_to_num(before, nan=0) < 50) & (np.nan_to_num(after, nan=0) < 50)
    return ~still


def build(root, step):
    """All flights of one data set on a common time grid. `step` is the grid step in centiseconds."""
    todo = flights(root)
    with ProcessPoolExecutor(4) as pool:
        tracks = dict(pool.map(read_bird, [p for birds in todo.values() for p in birds.values()]))
    out = {}
    for name, birds in sorted(todo.items()):
        ids = sorted(birds)
        t0 = min(tracks[birds[b]][:, 0].min() for b in ids)
        t1 = max(tracks[birds[b]][:, 0].max() for b in ids)
        n = int(round((t1 - t0) / step)) + 1
        data = np.full((len(ids), 4, n), np.nan)
        good = np.zeros((len(ids), n), bool)
        for i, b in enumerate(ids):
            a = tracks[birds[b]]
            back = np.flatnonzero(np.diff(a[:, 0]) <= 0)
            if len(back):                                   # a few files restart their clock: keep the longest piece
                cuts = np.concatenate([[0], back + 1, [len(a)]])
                k = np.argmax(np.diff(cuts))
                a = a[cuts[k]:cuts[k + 1]]
            at = np.round((a[:, 0] - t0) / step).astype(int)
            data[i][:, at] = a[:, 1:5].T
            fix = np.zeros(n)
            fix[at] = a[:, 5]
            enough = np.convolve(fix, np.ones(5), "same") >= 2     # at least 2 of the 5 nearest readings are real
            up = np.zeros(n, bool)
            up[at] = flying(a[:, 1], a[:, 2], step / 100)
            speed = np.hypot(data[i][2], data[i][3])
            good[i] = enough & up & np.isfinite(speed) & (speed > 1e-6)
        out[name] = dict(ids=ids, x=data[:, 0], y=data[:, 1], vx=data[:, 2], vy=data[:, 3], good=good, dt=step / 100)
    return out


def save(path, sets):
    flat = {}
    for flight in (f for s in sets for f in s.items()):
        name, d = flight
        for k in ("x", "y", "vx", "vy"):
            flat[f"{name}/{k}"] = d[k].astype(np.float32)
        flat[f"{name}/good"] = d["good"]
        flat[f"{name}/ids"] = np.array(d["ids"])
        flat[f"{name}/dt"] = d["dt"]
    np.savez_compressed(path, **flat)


def load(path):
    z = np.load(path)
    out = {}
    for key in z.files:
        name, k = key.split("/")
        v = z[key]
        out.setdefault(name, {})[k] = v.item() if k == "dt" else ([str(s) for s in v] if k == "ids" else v)
    for d in out.values():
        for k in ("x", "y", "vx", "vy"):
            d[k] = d[k].astype(float)
    return out


if __name__ == "__main__":
    d1, d2, target = sys.argv[1:4]
    sets = [build(d1, 20), build(d2, 10)]
    save(target, sets)
    for s in sets:
        for name, d in s.items():
            both = d["good"].sum(0)
            print(f"{name:5s} birds {len(d['ids']):2d}  grid {d['good'].shape[1] * d['dt'] / 60:5.1f} min   "
                  f"minutes flying per bird {d['good'].sum(1).mean() * d['dt'] / 60:5.1f}   "
                  f"minutes with 5 or more birds {(both >= 5).sum() * d['dt'] / 60:5.1f}")
