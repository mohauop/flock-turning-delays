"""Simulated flocks in which we decide who influences whom and how fast each bird reacts."""
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter1d


@nb.njit(cache=True)
def headings(w, rate, tau, own, own_time, common, steps, dt, keep, seed):
    """Headings only, straight from the model in theory.py. `own` is the strength of each bird's private turning
    (rad/s), which wanders with memory `own_time`; `common` is a turning tendency that every bird has at the same time."""
    np.random.seed(seed)
    n = len(rate)
    back = np.empty(n, np.int64)
    for i in range(n):
        back[i] = int(round(tau[i] / dt))
    size = back.max() + 1
    past = np.zeros((size, n))
    now = np.zeros(n)
    u = np.empty(n)
    for i in range(n):
        u[i] = own[i] * np.random.normal()
    fade = np.exp(-dt / own_time)
    kick = np.sqrt(1 - fade * fade)
    out = np.empty((n, steps // keep))
    for t in range(steps):
        past[t % size] = now
        new = np.empty(n)
        for i in range(n):
            seen = past[(t - back[i]) % size] if t >= back[i] else past[0]
            pull = 0.0
            for j in range(n):
                pull += w[i, j] * seen[j]
            new[i] = now[i] + dt * (rate[i] * (pull - now[i]) + u[i] + common[t])
            u[i] = fade * u[i] + kick * own[i] * np.random.normal()
        now = new
        if t % keep == keep - 1:
            out[:, t // keep] = now
    return out


@nb.njit(cache=True)
def fly(w, rate, tau, pref, own, own_time, common, cohesion, reach, catch_up, relax, gust, steps, dt, keep, seed,
        behind=1.0, push=-1, every=1500, angle=0.05, late=None, place=0.0, plan=None):
    """Birds that move. As above, plus: each bird steers towards the middle of the others (cohesion, full strength
    beyond `reach` metres), and speeds up when the others are ahead (catch_up) around its own preferred speed.

    late: each bird reacts to the common tendency `late` seconds after it appears (a slow bird).
    place = 1: the common tendency belongs to places on the route, so a bird flying ahead meets it earlier; 0: everybody
    gets it at the same moment.
    behind < 1: birds pay less attention to those behind them. push >= 0: that bird alone is turned by `angle` radians
    once in `every` steps, left and right in turn; compared with the same run without pushes this gives its true
    influence. plan: the same for an experiment that pushes different birds; plan[k] = +(i+1) or -(i+1) turns bird i left
    or right at the end of the k-th block of `every` steps, 0 leaves everybody alone."""
    np.random.seed(seed)
    n = len(rate)
    back = np.empty(n, np.int64)
    for i in range(n):
        back[i] = int(round(tau[i] / dt))
    size = back.max() + 1
    pc, ps, px, py = np.ones((size, n)), np.zeros((size, n)), np.zeros((size, n)), np.zeros((size, n))      # past cos, sin, x, y
    x, y, th, v, u = np.empty(n), np.empty(n), np.empty(n), pref.copy(), np.empty(n)
    nt, nv = np.empty(n), np.empty(n)
    for i in range(n):
        x[i], y[i] = 4 * np.random.normal(), 4 * np.random.normal()
        th[i] = 0.1 * np.random.normal()
        u[i] = own[i] * np.random.normal()
    fade = np.exp(-dt / own_time)
    kick = np.sqrt(1 - fade * fade)
    out = np.empty((5, n, steps // keep))
    ct, st = np.cos(th), np.sin(th)
    for t in range(steps):
        k = t % size
        pc[k], ps[k], px[k], py[k] = ct, st, x, y
        mx, my = x.mean(), y.mean()
        for i in range(n):
            s = (t - back[i]) % size if t >= back[i] else 0
            pull, cx, cy, total = 0.0, 0.0, 0.0, 0.0
            c, sn = ct[i], st[i]
            for j in range(n):
                if j != i:
                    ex, ey = px[s, j] - px[s, i], py[s, j] - py[s, i]
                    a = w[i, j] * (1.0 if ex * c + ey * sn >= 0 else behind)
                    pull += a * (ps[s, j] * c - pc[s, j] * sn)                 # sin(heading of j then - heading of i now)
                    cx += a * ex
                    cy += a * ey
                    total += a
            if total > 0:
                pull, cx, cy = pull / total, cx / total, cy / total
            far = np.sqrt(cx * cx + cy * cy)
            ahead = cx * c + cy * sn
            side = -cx * sn + cy * c
            steer = cohesion * side / max(far, reach)
            when = float(t)
            if late is not None:
                when -= late[i] / dt
            if place > 0:
                front = -((mx - x[i]) * c + (my - y[i]) * sn)
                when += place * min(max(front / v[i], -3.0), 3.0) / dt
            cue = common[min(max(int(when), 0), steps - 1)]
            nt[i] = th[i] + dt * (rate[i] * pull + steer + u[i] + cue)
            nv[i] = v[i] + dt * ((pref[i] - v[i]) / relax + catch_up * ahead) + gust * np.sqrt(dt) * np.random.normal()
            u[i] = fade * u[i] + kick * own[i] * np.random.normal()
        if push >= 0 and t % every == every - 1:
            nt[push] += angle if (t // every) % 2 == 0 else -angle
        if plan is not None and t % every == every - 1:
            who = plan[t // every]
            if who != 0:
                nt[abs(who) - 1] += angle if who > 0 else -angle
        for i in range(n):
            th[i], v[i] = nt[i], nv[i]
            ct[i], st[i] = np.cos(th[i]), np.sin(th[i])
            x[i] += dt * v[i] * ct[i]
            y[i] += dt * v[i] * st[i]
        if t % keep == keep - 1:
            q = t // keep
            out[0, :, q], out[1, :, q], out[2, :, q], out[3, :, q], out[4, :, q] = x, y, th, v, u
    return out


def true_pull(args, n, horizon, dt, keep, every=1500, angle=0.05, behind=1.0, late=None, place=0.0):
    """How far the others turn, `horizon` seconds after one bird alone was pushed (same noise in both runs; median
    over the other birds and over all pushes). Several horizons give one row each."""
    still = fly(*args, behind=behind, late=late, place=place)[2]
    ms, step = [int(round(h / dt / keep)) for h in np.atleast_1d(horizon)], every // keep
    out = np.empty((len(ms), n))
    for i in range(n):
        gap = fly(*args, behind=behind, push=i, every=every, angle=angle, late=late, place=place)[2] - still
        gap = np.angle(np.exp(1j * gap))                                        # a bird may make a full loop
        others = np.median(np.delete(gap, i, axis=0), axis=0)
        for k, m in enumerate(ms):
            first = np.arange(step - 1, gap.shape[1] - m - 1, step)             # first record with the push in it
            sign = np.where(np.arange(len(first)) % 2 == 0, 1, -1)
            jump = sign * (others[first + m] - others[first - 1]) / angle
            out[k, i] = np.median(jump[1:])
    return out if np.ndim(horizon) else out[0]


def equal(n):
    """Everyone counts the same."""
    return (np.ones((n, n)) - np.eye(n)) / (n - 1)


def leader(n, weight, who=0):
    """Every other bird gives `who` this share of its attention; the rest is split evenly. The leader watches all equally."""
    w = np.full((n, n), 0.0)
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            if i == who:
                w[i, j] = 1 / (n - 1)
            else:
                w[i, j] = weight if j == who else (1 - weight) / (n - 2)
    return w


def as_gps(x, y, dt, noise, smooth, seed):
    """Turn exact positions into what a GPS logger and the usual smoothing would give."""
    rng = np.random.default_rng(seed)
    x = gaussian_filter1d(x + noise * rng.standard_normal(x.shape), smooth / dt, axis=1)
    y = gaussian_filter1d(y + noise * rng.standard_normal(y.shape), smooth / dt, axis=1)
    return dict(x=x, y=y, vx=np.gradient(x, dt, axis=1), vy=np.gradient(y, dt, axis=1),
                good=np.ones(x.shape, bool), dt=dt)
