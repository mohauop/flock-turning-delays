"""Step 7. The experiment that would settle it: turn one bird at a time and watch the others.

Simulated flocks fly along the recorded turns of real flights. Every 10 s one bird is turned by 30 degrees (every bird once in
each block of ten pushes, in random order, left or right at random). The records get the usual GPS error. From them we
estimate how far the others follow each bird, and compare with the truth and with the two measures that need no pushes.

Each flock gets 80 pushes per bird. To see what fewer pushes can do, its record is cut into pieces with 2, 5, 10, 20 or 40
pushes per bird, and every piece is analysed as if it were the whole experiment.

The times and the smoothing below were chosen on simulated flocks: with the usual smoothing of 0.4 s a little of each push
leaks into the moments before it and the estimate comes out up to 40% too small."""
import common
import numpy as np
import delays
import flock
import influence
import study
import turning

N, EVERY, ANGLE = 10, 10.0, np.pi / 6
BEFORE, AFTER, SMOOTH = 0.4, 1.0, 0.2                          # s: when the others' direction is read, and the smoothing
PUSHES = (2, 5, 10, 20, 40, 80)                                # per bird
FLOCKS = 30                                                    # per kind and place
KINDS = ("slow leader", "equals")
FLIGHTS = {"circling": ("ff1", "ff2", "ff4", "ff5", "ff6", "ff10"), "homing": ("hf1", "hf2", "hf3", "hf4")}


def estimate(f, plan, rng):
    """How far the others follow each bird: {pushes per bird: turn of the others per unit push, pieces x birds}, the same for
    the p value of the test below, and the size (rad) of the turning that could not be foretold.

    Forecast: a linear rule from the headings and last turns of the other birds, fitted on the quiet parts of the same piece
    (from 4 s after a push until just before the next). The pushed bird itself is left out of the forecast, because smoothing
    lets a little of its push leak into the moments before it."""
    dt, total = f["dt"], N * max(PUSHES)
    a, b, s, every = (int(round(x / dt)) for x in (BEFORE, AFTER, 0.4, EVERY))
    h = np.unwrap(np.arctan2(f["vy"], f["vx"]), axis=1)
    h -= 2 * np.pi * np.round((h - h[0]).mean(1, keepdims=True) / (2 * np.pi))
    first = (np.arange(total) + 1) * every - 1                                 # first record with push k in it
    calm = first[:, None] + np.arange(int(round(4 / dt)) + a + 2 * s, every - 3 - b)
    who, sign = np.abs(plan[:total]) - 1, np.sign(plan[:total])
    rest = {m: np.empty((max(PUSHES), N)) for m in PUSHES}                     # unforeseen turn after each push
    for i in range(N):
        o = np.delete(h, i, axis=0)
        way = np.unwrap(np.angle(np.exp(1j * o).sum(0)))                       # direction of the flock without bird i

        def known(t):
            t = t - a
            return np.moveaxis(np.concatenate([np.ones((1,) + t.shape), o[1:, t] - o[:, t].mean(0), o[:, t] - o[:, t - s],
                                               o[:, t - s] - o[:, t - 2 * s]]), 0, -1)

        x, y = known(calm), way[calm + b] - way[calm - a]
        xx = np.concatenate([np.zeros((1,) + (x.shape[2],) * 2), np.cumsum(np.swapaxes(x, 1, 2) @ x, axis=0)])
        xy = np.concatenate([np.zeros((1, x.shape[2])), np.cumsum(np.einsum("kap,ka->kp", x, y), axis=0)])
        mine = np.flatnonzero(who == i)                                        # one push in every block of N
        z, turn = known(first[mine]), way[first[mine] + b] - way[first[mine] - a]
        for m in PUSHES:
            for j in range(0, max(PUSHES), m):
                u, v = j * N, (j + m) * N
                rule = np.linalg.solve(xx[v] - xx[u] + 1e-6 * (v - u) * np.eye(x.shape[2]), xy[v] - xy[u])
                rest[m][j:j + m, i] = sign[mine[j:j + m]] * (turn[j:j + m] - z[j:j + m] @ rule)
    pull = {m: np.array([rest[m][j:j + m].mean(0) / ANGLE for j in range(0, max(PUSHES), m)]) for m in PUSHES}
    p = {m: np.array([chance(rest[m][j:j + m], rng) for j in range(0, max(PUSHES), m)]) for m in PUSHES}
    last = rest[max(PUSHES)]
    return pull, p, float(np.sqrt(((last - last.mean(0)) ** 2).mean()))


def chance(r, rng, tries=999):
    """If it did not matter which bird was pushed, how often would the largest of the birds' means be at least this large?
    Shuffles the birds within every block of N pushes, which is how the pushes were drawn."""
    order = np.argsort(rng.random((tries,) + r.shape), axis=2)
    mixed = np.take_along_axis(np.broadcast_to(r, order.shape), order, axis=2).mean(1).max(1)
    return (1 + (mixed >= r.mean(0).max() - 1e-12).sum()) / (tries + 1)


def one(job):
    kind, place, seed, turn, dt, speed, spread = job
    rng = np.random.default_rng([seed, len(kind), len(place)])
    w, tau = flock.equal(N), rng.uniform(0.05, 0.9, N)
    if kind == "slow leader":
        w, tau[0] = flock.leader(N, 0.5), 1.0
    every, keep = int(EVERY / study.STEP), int(round(0.2 / study.STEP))
    blocks = N * max(PUSHES)
    steps = blocks * every + every
    long = np.resize(np.concatenate([turn, -turn[::-1]]), int(steps * study.STEP / dt) + 2)       # repeated to get enough
    cue = np.interp(np.arange(steps) * study.STEP, np.arange(len(long)) * dt, long) * (1 + study.RATE * tau.mean())
    plan = np.zeros(steps // every, np.int64)
    plan[:blocks] = np.concatenate([(rng.permutation(N) + 1) * rng.choice([-1, 1], N) for _ in range(max(PUSHES))])
    q = study.RULES
    args = (w, np.full(N, study.RATE), tau, np.full(N, speed), np.full(N, 0.5 * spread / 0.119), q["own_time"], cue, q["cohesion"],
            q["reach"], q["catch_up"], q["relax"], 0.8 * min(spread / 0.119, 1.0), steps, study.STEP, keep, int(rng.integers(1 << 30)))
    short = args[:12] + (int(900 / study.STEP),) + args[13:]
    truth, soon = flock.true_pull(short, N, (3.0, AFTER), study.STEP, keep, late=tau)
    raw = flock.fly(*args, late=tau, every=every, angle=ANGLE, plan=plan)
    pull, p, noise = estimate(flock.as_gps(raw[0], raw[1], 0.2, study.GPS, SMOOTH, seed + 1), plan, rng)
    out = dict(kind=kind, place=place, truth=truth, soon=soon, push=pull, p=p, noise=noise, lead={}, pull={})
    still = flock.fly(*args, late=tau)                                         # the same minutes of flight without pushes
    g = flock.as_gps(still[0], still[1], 0.2, study.GPS, 0.4, seed + 1)
    for m in PUSHES:
        size = m * N * every // keep
        for j in range(min(max(PUSHES) // m, 4)):
            part = {k: v[:, j * size:(j + 1) * size] if np.ndim(v) else v for k, v in g.items()}
            a = delays.analyse(part, 2.0)
            out["lead"].setdefault(m, []).append(delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0])
            if m * N * EVERY >= 240:
                h, ok = influence.courses(part, part["good"], np.arange(N))
                out["pull"].setdefault(m, []).append(influence.pull(h, ok, 0.2)["pull"])
    return out


if __name__ == "__main__":
    common.low_priority()
    flights = {f.name: f for f in common.load("flights.pkl")[0]}
    todo = []
    for place, names in FLIGHTS.items():
        for s in range(FLOCKS):
            f = flights[names[s % len(names)]]
            parts = turning.stretches(f.mask.sum(0) >= 3, int(20 / f.dt))
            turn = np.concatenate([f.turn[a:b] for a, b in parts])
            todo += [(k, place, s, turn, f.dt, f.speed, f.spread) for k in KINDS]
    got = common.run(one, todo, 2, "pushes")
    common.write("push.json", got)
    for place in FLIGHTS:
        for kind in KINDS:
            q = [x for x in got if x["kind"] == kind and x["place"] == place]
            t, u, e = (np.mean(v, 0) for v in ([x["truth"] for x in q], [x["soon"] for x in q], [x["push"][max(PUSHES)][0] for x in q]))
            print(f"{place} {kind}: turn of the others per unit push, bird 1 / the rest: lasting {t[0]:.3f} / {t[1:].mean():.3f}, after {AFTER} s "
                  f"{u[0]:.3f} / {u[1:].mean():.3f}, estimated {e[0]:.3f} / {e[1:].mean():.3f}; unforeseen turning {np.degrees(np.mean([x['noise'] for x in q])):.1f} deg")
            for what in ("push", "pull", "lead"):
                row = [(m, [(np.array(v), x["truth"]) for x in q for v in x[what].get(m, [])]) for m in PUSHES]
                print(f"      {what:5s}", " | ".join(f"{m}: first {np.mean([np.nanargmax(v) == 0 for v, _ in r]):.2f}, r {np.nanmean([study.corr(v, t) for v, t in r]):+.2f}"
                                                    for m, r in row if r))
            print("      p < .05", " | ".join(f"{m}: {np.mean(np.concatenate([x['p'][m] for x in q]) < 0.05):.2f}" for m in PUSHES))
