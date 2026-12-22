"""Step 5. Is the delay between two birds simply the distance between them (front to back) divided by their speed?

Nothing is fitted.     python run_distance.py <pigeons.npz>"""
import sys

import common
import numba as nb
import numpy as np
import delays
import pigeons
import turning

LIMITS = (25.0, 50.0, 100.0)                              # m, pairs further apart are left out
WINDOW = 60.0                                             # s, for following one pair through a flight


@nb.njit(cache=True)
def peak(ax, ay, bx, by, good, k):
    """Delay (in samples, refined) at which the two courses agree best."""
    c = np.zeros(2 * k + 1)
    n = len(ax)
    for m in range(-k, k + 1):
        s, q = 0.0, 0
        for t in range(max(0, -m), min(n, n - m)):
            if good[t] and good[t + m]:
                s += ax[t] * bx[t + m] + ay[t] * by[t + m]
                q += 1
        c[m + k] = s / q if q else np.nan
    b = np.argmax(c)
    if b == 0 or b == 2 * k or not c[b] > 0.5:
        return np.nan
    d = c[b - 1] - 2 * c[b] + c[b + 1]
    return b - k + (0.5 * (c[b - 1] - c[b + 1]) / d if d < 0 else 0.0)


def one(job):
    name, file, near = job
    f = pigeons.load(file)[name]
    dt, g = f["dt"], f["good"]
    a = delays.analyse(f, 3.0, near)
    speed = np.maximum(np.hypot(np.nan_to_num(f["vx"]), np.nan_to_num(f["vy"])), 1e-9)
    z = np.where(g, (np.nan_to_num(f["vx"]) + 1j * np.nan_to_num(f["vy"])) / speed, 0)
    p = np.nan_to_num(f["x"]) + 1j * np.nan_to_num(f["y"])
    pairs, windows = [], []
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            m = g[i] & g[j] & (np.abs(p[i] - p[j]) < near)
            way = z[i] + z[j]
            way = way / np.maximum(np.abs(way), 1e-9)
            r = (p[i] - p[j]) * np.conj(way)                               # real part: i ahead of j; imaginary: to the left
            v = 0.5 * (speed[i] + speed[j])
            if m.sum() * dt < 60:
                continue
            plain = r.real[m].mean() / v[m].mean()
            if np.nan_to_num(a["top"][i, j]) > 0.5:
                head = move = side = shared = 0.0
                for s, e in turning.stretches(m, int(10 / dt)):
                    q = slice(s, e)
                    wi = np.gradient(np.unwrap(np.angle(z[i, q])), dt)
                    wj = np.gradient(np.unwrap(np.angle(z[j, q])), dt)
                    w = 0.5 * (wi + wj)
                    off = np.angle(z[i, q] * np.conj(z[j, q]))
                    head += (w * off).sum()
                    move += (w * w * r.real[q]).sum()
                    side += (w * np.gradient(r.imag[q], dt)).sum()
                    shared += (wi * wj * np.cos(off)).sum()
                if shared > 0:
                    pairs.append((a["fine"][i, j], plain, head / shared, (move + side) / shared / v[m].mean(), a["overlap"][i, j] * dt / 60))
            size = int(WINDOW / dt)
            for s in range(0, len(m) - size + 1, size):
                q = slice(s, s + size)
                if m[q].mean() < 0.8:
                    continue
                d = peak(z[i, q].real, z[i, q].imag, z[j, q].real, z[j, q].imag, m[q], int(3 / dt)) * dt
                if np.isfinite(d):
                    windows.append((i * 100 + j, d, r.real[q][m[q]].mean() / v[q][m[q]].mean()))
    return name, near, np.array(pairs).reshape(-1, 5), np.array(windows).reshape(-1, 3)


def fit(y, x):
    """r, slope through zero, and share of the variance of y explained when x itself is the prediction."""
    return np.array([np.corrcoef(x, y)[0, 1], (x * y).sum() / (x * x).sum(), 1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()])


def with_error(parts, pick, seed=0, repeats=2000):
    """fit() for all flights together, and its 95% range when whole flights are drawn again at random."""
    rng = np.random.default_rng(seed)
    parts = [pick(q) for q in parts if len(q)]
    whole = fit(*np.concatenate(parts).T)
    rep = np.array([fit(*np.concatenate([parts[k] for k in rng.integers(len(parts), size=len(parts))]).T) for _ in range(repeats)])
    return dict(r=whole[0], slope=whole[1], explained=whole[2], low=np.quantile(rep, 0.025, 0), high=np.quantile(rep, 0.975, 0),
                n=int(sum(map(len, parts))), flights=len(parts))


GROUPS = {"circling flights, 2008": lambda k: k[:2] == "ff" and k[2].isdigit(), "circling flights, newer": lambda k: k[2] in "ABC",
          "homing flights, 2008": lambda k: k[:2] == "hf"}

if __name__ == "__main__":
    common.low_priority()
    names = list(pigeons.load(sys.argv[1]))
    one((names[0], sys.argv[1], 25.0))
    got = common.run(one, [(k, sys.argv[1], d) for d in LIMITS for k in names], note="distance")
    out, dots = [], {}
    for near in LIMITS:
        for lab, pick in GROUPS.items():
            rows = [g for g in got if g[1] == near and pick(g[0])]
            pairs = [g[2][np.abs(g[2][:, 0]) < 2.9] for g in rows]
            for what, col in (("distance / speed", 1), ("full geometry", 3), ("heading lead", 2)):
                r = with_error(pairs, lambda q: q[:, [0, col]])
                out.append(dict(near=near, group=lab, test=what) | r)
                print(f"< {near:3.0f} m  {lab:26s} {what:17s} r {r['r']:.3f} [{r['low'][0]:.2f}, {r['high'][0]:.2f}]  slope {r['slope']:.3f} [{r['low'][1]:.2f}, {r['high'][1]:.2f}]"
                      f"  explained {r['explained']:.3f} [{r['low'][2]:.2f}, {r['high'][2]:.2f}]  n {r['n']}")
            inside = []
            for g in rows:                                                  # changes inside a pair: its own mean is removed
                w = g[3][np.abs(g[3][:, 1]) < 2.9] if len(g[3]) else g[3]
                for k in np.unique(w[:, 0]) if len(w) else ():
                    q = w[w[:, 0] == k, 1:]
                    if len(q) >= 4:
                        inside.append(q - q.mean(0))
            r = with_error(inside, lambda q: q, repeats=500)
            out.append(dict(near=near, group=lab, test="same pair, minute by minute") | r)
            print(f"< {near:3.0f} m  {lab:26s} same pair, minute by minute: r {r['r']:.3f} [{r['low'][0]:.2f}, {r['high'][0]:.2f}] slope {r['slope']:.3f}  pairs {r['flights']}, minutes {r['n']}")
            dots[f"{near:.0f}|{lab}"] = dict(pairs=np.concatenate(pairs)[:, :4], inside=np.concatenate(inside) if inside else [])
    common.write("distance.json", dict(tests=out, dots=dots))
