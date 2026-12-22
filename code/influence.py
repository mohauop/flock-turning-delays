"""How far does the flock turn after one bird turns?

Every bird's turn in the next time step is fitted by the headings now and the turns of the last few steps:

    h_i(t+s) - h_i(t) = sum_j a_ij h_j(t) + sum_k sum_j g_ij(k) [h_j(t-(k-1)s) - h_j(t-ks)] + e_i(t),   sum_j a_ij = 0

(a vector error-correction model, the tool that economists use to find which market leads a price). The part e_i is
what bird i did that nobody could have foretold. Then we push one bird by one unit and let the fitted equations run:
the mean turn of the OTHER birds after `horizon` seconds is that bird's pull on the flock.

The settings below (step 0.4 s, 3 lags, horizon 1.2 s) were chosen on simulated flocks, before any real flight was used.
"""
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter1d

STEP, LAGS, HORIZON = 0.4, 3, 1.2


def courses(f, group, birds, smooth=0.0):
    """Headings of the chosen birds without jumps of 360 degrees, and the times when all of them fly together
    (all recorded, all in the main group, none turned more than 90 degrees away from the flock). `smooth` (s) adds
    smoothing inside each unbroken stretch."""
    g = group[birds].all(0)
    z = (f["vx"][birds] + 1j * f["vy"][birds])
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(g, z / np.abs(z), 0)
    way = z.sum(0)
    off = np.angle(z * np.conj(way))
    ok = g & (np.abs(off) < np.pi / 2).all(0) & (np.abs(way) > 0)
    h = np.zeros(z.shape)
    edge = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for a, b in zip(edge[::2], edge[1::2]):
        h[:, a:b] = np.unwrap(np.angle(way[a:b])) + off[:, a:b]
        if smooth > 0 and b - a > 5:
            h[:, a:b] = gaussian_filter1d(h[:, a:b], smooth / f["dt"], axis=1, mode="nearest")
    return h, ok


def together(f, group, least_birds=7, least_minutes=4.0):
    """The largest set of birds recorded together for long enough. Starting from all birds, the one whose absence frees
    the most common time is left out, again and again. None if fewer than `least_birds` would be left."""
    gap = int(round(STEP / f["dt"]))

    def minutes(birds):
        return len(rows(courses(f, group, birds)[1], LAGS, gap)) * f["dt"] / 60

    birds = np.flatnonzero(group.sum(1) * f["dt"] / 60 > 1.0)
    while len(birds) >= least_birds:
        if minutes(birds) >= least_minutes:
            return birds
        birds = np.delete(birds, int(np.argmax([minutes(np.delete(birds, i)) for i in range(len(birds))])))
    return None


def rows(usable, lags, gap):
    """Times t for which everything from t - lags*gap to t + gap is usable."""
    bad = np.concatenate([[0], np.cumsum(~usable)])
    t = np.arange(lags * gap, len(usable) - gap)
    return t[bad[t + gap + 1] - bad[t - lags * gap] == 0]


def design(h, t, lags, gap):
    """What every bird may react to: headings relative to bird 0 now, and the last turns of all birds."""
    return np.vstack([h[1:, t] - h[0, t]] + [h[:, t - (k - 1) * gap] - h[:, t - k * gap] for k in range(1, lags + 1)])


def solve(xx, xy, ridge=1e-8):
    s = np.sqrt(np.diag(xx))
    return np.linalg.solve(xx / np.outer(s, s) + ridge * np.eye(len(xx)), xy / s[:, None]) / s[:, None]


@nb.njit(cache=True)
def response(b, n, lags, steps):
    """Mean turn of the other birds (first table) and of the bird itself (second), 0 ... steps after a unit push."""
    out, own = np.zeros((n, steps + 1)), np.zeros((n, steps + 1))
    for i in range(n):
        h = np.zeros((lags + steps + 1, n))
        h[lags, i] = 1.0
        for t in range(lags, lags + steps):
            for m in range(n):
                v = h[t, m]
                for j in range(1, n):
                    v += b[j - 1, m] * (h[t, j] - h[t, 0])
                for k in range(lags):
                    for j in range(n):
                        v += b[n - 1 + k * n + j, m] * (h[t - k, j] - h[t - k - 1, j])
                h[t + 1, m] = v
        for t in range(steps + 1):
            own[i, t] = h[lags + t, i]
            out[i, t] = (h[lags + t].sum() - h[lags + t, i]) / (n - 1)
    return out, own


@nb.njit(cache=True)
def true_response(w, rate, tau, horizon, dt):
    """The same quantity for a flock whose rules are known (headings only, noise switched off)."""
    n = len(rate)
    back = np.empty(n, np.int64)
    for i in range(n):
        back[i] = int(round(tau[i] / dt))
    m0, m = back.max() + 1, int(round(horizon / dt))
    out = np.empty(n)
    for p in range(n):
        h = np.zeros((m0 + m + 1, n))
        h[m0, p] = 1.0
        for t in range(m0, m0 + m):
            for i in range(n):
                seen = 0.0
                for j in range(n):
                    seen += w[i, j] * h[t - back[i], j]
                h[t + 1, i] = h[t, i] + dt * rate[i] * (seen - h[t, i])
        out[p] = (h[-1].sum() - h[-1, p]) / (n - 1)
    return out


def pull(h, usable, dt, step=STEP, lags=LAGS, horizon=HORIZON, block=30.0, repeats=0, seed=0):
    """Pull of every bird on the flock. `repeats` > 0 adds a bootstrap over blocks of `block` seconds."""
    n, gap = len(h), int(round(step / dt))
    steps = int(round(horizon / step))
    t = rows(usable, lags, gap)
    x, y = design(h, t, lags, gap), h[:, t + gap] - h[:, t]
    label = (t * dt / block).astype(int)
    cut = [np.flatnonzero(label == k) for k in np.unique(label)]
    xx = np.array([x[:, c] @ x[:, c].T for c in cut])
    xy = np.array([x[:, c] @ y[:, c].T for c in cut])
    curve, own = response(solve(xx.sum(0), xy.sum(0)), n, lags, steps)
    out = dict(pull=curve[:, -1], curve=curve, own=own, minutes=len(t) * dt / 60)
    if repeats:
        rng = np.random.default_rng(seed)
        rep = []
        for _ in range(repeats):
            k = np.bincount(rng.integers(len(cut), size=len(cut)), minlength=len(cut))
            rep.append(response(solve(np.tensordot(k, xx, 1), np.tensordot(k, xy, 1)), n, lags, steps)[0][:, -1])
        out["repeats"] = np.array(rep)
    return out
