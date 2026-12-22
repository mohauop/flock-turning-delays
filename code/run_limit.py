"""Step 11. How strong could a single leader be without being noticed?

One bird gets a share q of everybody's attention; it watches all the others alike. We look at how unequal pull is (its
spread between birds, standard deviation divided by mean) and compare with the real flights. Two versions:

    alike      the birds do not differ in anything else (the careful version: nothing else makes pull unequal)
    uneven     they also differ in reaction time, restlessness, preferred speed and quality of their GPS

With q the leader has the share q / (1 + q) of all influence.     python run_limit.py"""
import common
import numpy as np
import flock
import influence
import study
from study import GPS, QUICK, RATE, RULES, STEP

SHARES = (0.0, 0.3, 0.5, 0.7, 0.9)
REPEATS = 6


def one(job):
    version, q, k, seed = job
    fl = common.load("flights.pkl")[0][k]
    rng = np.random.default_rng([seed, k, int(100 * q), len(version)])
    n = len(fl.ids)
    who = int(rng.choice(fl.birds))
    w = flock.leader(n, q, who) if q > 0 else flock.equal(n)
    tau, own, pref, gps = np.full(n, 0.3), np.full(n, fl.own), np.full(n, fl.speed), np.full(n, GPS)
    if version == "uneven":
        z = rng.standard_normal(n)
        tau = QUICK + fl.slow * (z - z.min())
        own = own * rng.uniform(0.5, 1.5, n)
        pref = pref + 0.5 * rng.standard_normal(n)
        gps = np.minimum(GPS * np.exp(rng.standard_normal(n)), 0.6)
    keep = int(round(fl.dt / STEP))
    steps = len(fl.turn) * keep
    cue = np.interp(np.arange(steps) * STEP, np.arange(len(fl.turn)) * fl.dt, fl.turn) * (1 + RATE * tau.mean())
    raw = flock.fly(w, np.full(n, RATE), tau, pref, own, RULES["own_time"], cue, RULES["cohesion"], RULES["reach"], RULES["catch_up"], RULES["relax"],
                    0.8 * min(fl.spread / 0.119, 1.0), steps, STEP, keep, int(rng.integers(1 << 30)), late=tau)
    f = flock.as_gps(raw[0], raw[1], fl.dt, gps[:, None], fl.smooth, int(rng.integers(1 << 30)))
    h, ok = influence.courses(f, fl.mask, fl.birds, 0.35 if fl.newer else 0.0)
    p = influence.pull(h, ok, f["dt"])["pull"]
    i = list(fl.birds).index(who)
    return dict(version=version, q=q, flight=fl.name, seed=seed, spread=float(p.std() / p.mean()), part=float(p[i] / np.abs(p).sum()), first=bool(p[i] == p.max()))


if __name__ == "__main__":
    common.low_priority()
    use = [k for k, f in enumerate(common.load("flights.pkl")[0]) if f.birds is not None]
    got = common.run(one, [(v, q, k, s) for v in ("alike", "uneven") for q in SHARES for s in range(REPEATS) for k in use], 5, "one leader")
    common.write("limit.json", got)
    real = np.array([v["pull_spread"] for v in common.read("real.json")["pull"].values()])
    print("real flights: %.2f +- %.2f" % (real.mean(), real.std(ddof=1) / len(real) ** 0.5))
    for v in ("alike", "uneven"):
        for q in SHARES:
            x = [g for g in got if g["version"] == v and g["q"] == q]
            m = [np.mean([g["spread"] for g in x if g["seed"] == s]) for s in range(REPEATS)]
            print(f"{v:7s} q {q:.1f} share of influence {q / (1 + q) if q else 1 / 9:.2f}: spread {np.mean(m):.2f} (studies {min(m):.2f} to {max(m):.2f}), "
                  f"leader has the most pull in {np.mean([g['first'] for g in x]):.0%}")
