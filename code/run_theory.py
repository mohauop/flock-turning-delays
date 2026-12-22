"""Step 3. Test the lag formula (theory.py) on flocks whose rules we know, and follow a leader that reacts slowly."""
import common
import numpy as np
import delays
import flock
import theory
from scipy.signal import lfilter

STEP, GRID, BIRDS = 0.02, 10, 10                          # s; one record every GRID steps


def measured(th, dt, longest=5.0):
    k = int(round(longest / dt))
    lags = np.arange(-k, k + 1)
    zero = np.zeros(th.shape)
    c, _ = delays.correlation(np.cos(th), np.sin(th), np.ones(th.shape, bool), zero, zero, lags, 1.0)
    return delays.best_lag(c, lags, dt)


def network(kind, n, rng):
    if kind == "all alike":
        return flock.equal(n)
    if kind == "one leader":
        return flock.leader(n, 0.5)
    if kind == "ring":                                    # A watches mostly B, B watches C, ... the last watches A
        w = 0.3 * flock.equal(n)
        w[np.arange(n), (np.arange(n) + 1) % n] += 0.7
        return w
    while True:                                           # each bird watches three others, unequally
        w = np.zeros((n, n))
        for i in range(n):
            w[i, rng.choice([j for j in range(n) if j != i], 3, replace=False)] = rng.dirichlet(np.ones(3))
        if (np.linalg.matrix_power((w > 0) + np.eye(n), n) > 0).all():
            return w


def turns(kind, memory, steps, rng, n):
    """Who starts the turns: everybody together, everybody alone, or one bird."""
    fade = np.exp(-STEP / memory)
    cue = np.zeros(steps)
    if kind == "together":
        cue = 0.2 * lfilter([np.sqrt(1 - fade * fade)], [1, -fade], rng.standard_normal(steps))
        own = np.full(n, 0.02)
        return cue, own, 0.04 + np.diag(own ** 2)
    own = rng.uniform(0.2, 0.6, n) if kind == "alone" else np.where(np.arange(n) == 0, 1.0, 0.02)
    return cue, own, np.diag(own ** 2)


def compare(job):
    net, start, memory, seed = job
    rng = np.random.default_rng([seed, len(net), len(start), int(memory)])
    n, steps = BIRDS, int(3600 / STEP)
    w = network(net, n, rng)
    rate, tau = rng.uniform(1.5, 4.0, n), rng.uniform(0.1, 0.8, n)
    cue, own, s = turns(start, memory, steps, rng, n)
    th = flock.headings(w, rate, tau, own, memory, cue, steps, STEP, GRID, seed)[:, 100:]
    lag, pi, r, h = theory.lags(w, rate, tau, s)
    grid, fine, top = measured(th, STEP * GRID)
    up = np.triu_indices(n, 1)
    a = delays.links(grid, top, 0.5)
    return dict(net=net, start=start, memory=memory, theory=(lag[None, :] - lag[:, None])[up], measured=fine[up],
                loops=int(delays.loops(a)), links=int(a.sum()), share=delays.ranking(fine)[1],
                influence=pi / rate / (pi @ r), lead=-lag)


def leader(job):
    """One bird gets `weight` of everybody's attention and reacts `extra` seconds later than the others."""
    weight, extra, start, seed = job
    rng = np.random.default_rng([seed, int(weight * 100), int(extra * 100), len(start)])
    n, steps = BIRDS, int(3600 / STEP)
    w = flock.leader(n, weight)
    rate, tau = np.full(n, 2.5), np.full(n, 0.3)
    tau[0] += extra
    fade = np.exp(-STEP / 10.0)
    cue, own = np.zeros(steps), np.full(n, 0.02)
    s = np.diag(own ** 2)
    if start == "together":
        cue = 0.2 * lfilter([np.sqrt(1 - fade * fade)], [1, -fade], rng.standard_normal(steps))
        s = s + 0.04
    else:
        own = np.full(n, 0.3)
        s = np.diag(own ** 2)
    th = flock.headings(w, rate, tau, own, 10.0, cue, steps, STEP, GRID, seed)[:, 100:]
    lag, pi, r, h = theory.lags(w, rate, tau, s)
    lead = delays.ranking(measured(th, STEP * GRID)[1])[0]
    v = pi / rate / (pi @ r)
    return dict(weight=weight, extra=extra, start=start, ratio=v[0] / v[1:].mean(), theory=lag[1:].mean() - lag[0],
                measured=lead[0] - lead[1:].mean())


if __name__ == "__main__":
    common.low_priority()
    compare(("all alike", "together", 20.0, 0)), leader((0.5, 0.2, "together", 0))
    nets, starts = ("all alike", "one leader", "random", "ring"), ("together", "alone", "one bird")
    a = common.run(compare, [(k, s, m, q) for m in (5.0, 20.0) for k in nets for s in starts for q in range(12)], 6, "formula")
    b = common.run(leader, [(w, e, s, q) for s in ("together", "alone") for w in (1 / 9, 0.3, 0.6)
                            for e in np.arange(0, 1.01, 0.1) for q in range(4)], 8, "slow leader")
    common.write("theory.json", dict(formula=a, leader=b))
    for m in (5.0, 20.0):
        for k in nets:
            for s in starts:
                q = [x for x in a if (x["net"], x["start"], x["memory"]) == (k, s, m)]
                p, y = np.concatenate([x["theory"] for x in q]), np.concatenate([x["measured"] for x in q])
                ok = np.isfinite(y) & (np.abs(p) < 4.8)
                print(f"{m:3.0f} s {k:10s} {s:8s} r {np.corrcoef(p[ok], y[ok])[0, 1]:.3f} slope {(p * y)[ok].sum() / (p * p)[ok].sum():.3f} "
                      f"error {np.sqrt(np.mean((p - y)[ok] ** 2)):.3f} s of {y[ok].std():.2f}; loops in {sum(x['loops'] > 0 for x in q)}/{len(q)}; left out {(~ok).sum()}")
