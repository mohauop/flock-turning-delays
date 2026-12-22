"""Step 4. Flocks with known leaders: which measure finds the birds that really steer the flock?

The truth is measured in the simulation itself: one bird alone is pushed, the same flight is flown again without the push,
and the difference between the courses of the other birds is read 3 s later. 9 birds, up to 15 minutes, real turning
histories, GPS error and smoothing as in the real records."""
import common
import numpy as np
import delays
import flock
import study
import turning

N = 9
KINDS = {"quick leader": "one bird gets half of the attention and reacts quickly",
         "slow leader": "one bird gets half of the attention and reacts slowly",
         "unequal attention": "attention is spread unequally, independent of reaction time",
         "equals": "all birds have the same influence"}


def one(job):
    kind, late, seed, turn, dt = job
    rng = np.random.default_rng([seed, len(kind), int(late)])
    w, tau = flock.equal(N), rng.uniform(0.05, 0.9, N)
    if kind == "quick leader":
        w, tau[0] = flock.leader(N, 0.5), 0.1
    if kind == "slow leader":
        w, tau[0] = flock.leader(N, 0.5), 1.0
    if kind == "unequal attention":
        w = np.tile(rng.lognormal(0, 0.9, N), (N, 1))
        np.fill_diagonal(w, 0)
        w /= w.sum(1, keepdims=True)
    q, keep = study.RULES, int(round(0.2 / study.STEP))
    steps = int(len(turn) * dt / study.STEP)
    cue = np.interp(np.arange(steps) * study.STEP, np.arange(len(turn)) * dt, turn) * (1 + study.RATE * tau.mean())
    args = (w, np.full(N, study.RATE), tau, np.full(N, 12.4), np.full(N, 0.5), q["own_time"], cue, q["cohesion"],
            q["reach"], q["catch_up"], q["relax"], 0.8, steps, study.STEP, keep, int(rng.integers(1 << 30)))
    slow = tau if late else None
    truth = flock.true_pull(args, N, 3.0, study.STEP, keep, late=slow)
    raw = flock.fly(*args, late=slow)
    f = flock.as_gps(raw[0], raw[1], 0.2, study.GPS, 0.4, seed + 1)
    f["ids"] = list(range(N))
    r = study.look(f, f["good"], np.arange(N), False, tries=0)
    order = lambda v: int((v > v[0]).sum()) + 1
    return dict(kind=kind, late=late, truth=truth, lead=r["lead"], pull=r["pull"], front=r["front"],
                by_lead=study.corr(r["lead"], truth), by_front=study.corr(r["front"], truth),
                by_pull=study.corr(r["pull"], truth), rank_lead=order(r["lead"]), rank_pull=order(r["pull"]),
                pull_spread=r["pull_spread"])


if __name__ == "__main__":
    common.low_priority()
    flights = [f for f in common.load("flights.pkl")[0] if f.name in ("ff1", "ff2", "ff5", "ff6", "ff8", "ff9")]
    turns = []
    for f in flights:                                                            # long unbroken parts, joined
        parts = turning.stretches(f.mask.sum(0) >= 3, int(20 / f.dt))
        turns.append((np.concatenate([f.turn[a:b] for a, b in parts])[:int(900 / f.dt)], f.dt))
    one(("equals", False, 0, turns[0][0][:900], 0.2))
    got = common.run(one, [(k, late, s, *turns[s % 6]) for late in (False, True) for k in KINDS for s in range(48)], 6, "leaders")
    common.write("leaders.json", got)
    for late in (False, True):
        for k in KINDS:
            q = [x for x in got if x["kind"] == k and x["late"] == late]
            m = lambda key: np.nanmean([x[key] for x in q])
            print(f"{'slow birds also late for the cue' if late else 'cue reaches all at once':33s} {k:18s} r with truth: delay {m('by_lead'):+.2f}  "
                  f"position {m('by_front'):+.2f}  pull {m('by_pull'):+.2f} | place of bird 1 by delay {m('rank_lead'):.1f}, by pull {m('rank_pull'):.1f} of {N}"
                  f" | true share of bird 1 {np.mean([x['truth'][0] / x['truth'].sum() for x in q]):.2f} | spread of pull {m('pull_spread'):.2f}")
