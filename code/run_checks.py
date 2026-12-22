"""Step 8. Does anything hang on our choices?     python run_checks.py <pigeons.npz>

a) settings of the pull measure   b) lowest correlation at which a pair gets an arrow   c) size of the main group
d) are the copies like the real flights in other ways?   e) can private turns alone move a flock like the real ones?"""
import sys

import common
import delays
import flock
import influence
import numpy as np
import pigeons
import study
import turning

SETTINGS = [(s, k) for s in (0.2, 0.4, 0.6) for k in (2, 3, 4)]
HORIZONS = (0.8, 1.2, 1.8, 2.4)
LEAST = (0.3, 0.5, 0.7, 0.9, 0.95)
REPEATS = 5
#        what is needed from which flights
NEED = {"real": ("pull", "least", "typical"), "equals": ("pull", "least", "typical"), "equals, prompt": ("pull",), "equals, varied": ("least",), "equals, fast": ("typical",), "hierarchy": ("typical", "pull")}


def typical(f, group):
    """Plain facts about a flight: how tight, how aligned, how fast it turns."""
    p = np.where(group, np.nan_to_num(f["x"]) + 1j * np.nan_to_num(f["y"]), np.nan)
    v = np.hypot(np.nan_to_num(f["vx"]), np.nan_to_num(f["vy"]))
    n = len(p)
    gap = np.array([np.nanmedian(np.abs(p[i] - p[j])) for i in range(n) for j in range(i + 1, n) if (group[i] & group[j]).sum() > 100])
    busy = group.sum(0) >= 3
    mid = np.nanmean(p[:, busy], 0)
    way = np.where(group, (np.nan_to_num(f["vx"]) + 1j * np.nan_to_num(f["vy"])) / np.maximum(v, 1e-9), 0)[:, busy].sum(0)
    way = way / np.maximum(np.abs(way), 1e-9)
    r = (p[:, busy] - mid) * np.conj(way)
    lim = np.abs(r) < 50
    return dict(distance=float(np.median(gap)), length=float(np.sqrt(np.nanmean(r.real[lim] ** 2))), width=float(np.sqrt(np.nanmean(r.imag[lim] ** 2))),
                heading=turning.spread(f, group), turning=float(turning.along(f, group)[group.sum(0) >= 2].std()), speed=float(np.median(v[group])))


def rule(a, front, speed):
    """Delay against distance ahead divided by speed, over all pairs with a clear delay."""
    up = np.triu_indices(len(front), 1)
    x, y = (front[:, None] - front[None, :])[up] / speed, a["fine"][up]
    ok = np.isfinite(x) & np.isfinite(y) & (np.nan_to_num(a["top"][up]) > 0.5)
    return np.column_stack([x[ok], y[ok]])


def facts(p, lead, front):
    """Pull with lead, pull with position, spread of pull, share of the strongest bird, mean pull."""
    return study.corr(p, lead), study.corr(p, front), float(p.std() / p.mean()), float(p.max() / np.abs(p).sum()), float(p.mean())


def over_flights(v):
    """Means over flights of the first three facts and of the share of the strongest bird. The spread is divided by the
    mean pull, which can come close to zero when the fitted equations are unstable, so its median is given as well, with
    the median of the mean pull and the number of flights in which the mean pull is not even positive."""
    v = np.array(v, float)
    return [*np.nanmean(v[:, :3], 0), np.median(v[:, 2]), v[:, 3].mean(), np.median(v[:, 4]), int((v[:, 4] <= 0).sum())]


def one(job):
    what, k, seed, file = job
    flights, look = common.load("flights.pkl")
    fl = flights[k]
    if what == "real":
        f = pigeons.load(file)[fl.name]
        group = turning.main_group(f)
    else:
        trait, order = study.nature(np.random.default_rng([77, seed]), sorted({b for q in flights for b in q.ids}))
        f = study.copy(fl, what, seed, trait, order)
        group = fl.mask
    a = delays.analyse(dict(f, good=group), 2.0)
    front = study.ahead(f, group)
    out = dict(name=fl.name, what=what, seed=seed, least={})
    if "typical" in NEED[what]:
        out.update(typical=typical(f, group), rule=rule(a, front, fl.speed))
    for c in LEAST if "least" in NEED[what] else (0.5,):
        use = np.nan_to_num(a["top"]) > c
        net = delays.describe(delays.links(a["grid"], a["top"], c), 0 if fl.newer else 500)
        lead, share = delays.ranking(a["fine"], use)
        up = np.triu_indices(len(use), 1)
        arrow = np.abs(a["grid"][up][use[up] & (a["grid"][up] != 0)])
        out["least"][c] = dict(ids=fl.ids, links=net["links"], loops=net["loops"], p=net["p"], share=share, lead=lead, front=front, arrow=arrow,
                               pairs=int(np.isfinite(a["top"][up]).sum()), lead_front=study.corr(lead, front))
    if fl.birds is not None and "pull" in NEED[what]:
        lead = out["least"][0.5]["lead"]
        h, ok = influence.courses(f, group, fl.birds, 0.35 if fl.newer else 0.0)
        out["pull"] = {}
        for step, lags in SETTINGS:
            c = influence.pull(h, ok, f["dt"], step, lags, max(HORIZONS))["curve"]
            for m in HORIZONS:
                p = c[:, int(round(m / step))]
                out["pull"][f"{step}|{lags}|{m}"] = facts(p, lead[fl.birds], front[fl.birds])
        if what == "real":
            for near in (50.0, 200.0):
                g = turning.main_group(f, near)
                b = influence.together(f, g)
                if b is not None:
                    h, ok = influence.courses(f, g, b, 0.35 if fl.newer else 0.0)
                    p = influence.pull(h, ok, f["dt"])["pull"]
                    aa = delays.analyse(dict(f, good=g), 2.0)
                    ll = delays.ranking(aa["fine"], np.nan_to_num(aa["top"]) > 0.5)[0]
                    out["pull"][f"group {near:.0f} m"] = facts(p, ll[b], study.ahead(f, g)[b])
    return out


def private(job):
    """Remove the shared cue and make the birds' own turns so strong that the flock turns as much as the real one.
    Returns the spread of directions, and how far the first bird is ahead of the second."""
    k, who = job
    fl = common.load("flights.pkl")[0][k]
    n, keep = len(fl.ids), int(round(fl.dt / study.STEP))
    steps = min(len(fl.turn), int(600 / fl.dt)) * keep
    goal = fl.turn[fl.mask.sum(0) >= 2].std()
    w = flock.equal(n) if who == "all" else flock.leader(n, 0.9)
    share = np.ones(n) if who == "all" else np.where(np.arange(n) == 0, 1.0, 0.0)
    own, q, best = 0.5, study.RULES, None
    for _ in range(7):
        raw = flock.fly(w, np.full(n, study.RATE), np.full(n, 0.3), np.full(n, fl.speed), 0.02 + own * share, 2.0, np.zeros(steps),
                        q["cohesion"], q["reach"], q["catch_up"], q["relax"], 0.8 * min(fl.spread / 0.119, 1.0), steps, study.STEP, keep, 7)
        f = flock.as_gps(raw[0], raw[1], fl.dt, study.GPS, fl.smooth, 8)
        got = turning.along(f, f["good"]).std()
        if best is None or abs(np.log(got / goal)) < abs(np.log(best[0] / goal)):
            best = got, turning.spread(f, f["good"]), f
        own *= min(max(goal / got, 0.3), 3.0) ** 0.6
    a = delays.analyse(best[2], 3.0)
    lead = delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0]
    lead = np.sort(lead[np.isfinite(lead)])
    return dict(name=fl.name, who=who, turning=(goal, best[0]), spread=(fl.spread, best[1]), gap=float(lead[-1] - lead[-2]) if len(lead) > 1 else np.nan)


if __name__ == "__main__":
    common.low_priority()
    flights = common.load("flights.pkl")[0]
    every = list(range(len(flights)))
    use = {"equals": every, "equals, prompt": [k for k in every if flights[k].birds is not None], "equals, varied": [k for k in every if not flights[k].newer], "equals, fast": every, "hierarchy": every}
    alone = common.run(private, [(k, w) for w in ("all", "one") for k in every], 2, "private turns")
    jobs = [("real", k, 0, sys.argv[1]) for k in every] + [(w, k, 500 + s, "") for w in use for s in range(REPEATS) for k in use[w]]
    got = common.run(one, jobs, 4, "checks")
    out = dict(private=alone, pull={}, least={}, typical={}, rule={})
    old = lambda x: x["name"][2].isdigit()
    for w in NEED:
        rows = [g for g in got if g["what"] == w]
        if "pull" in NEED[w]:
            pulls = [g["pull"] for g in rows if "pull" in g]
            out["pull"][w] = {s: over_flights([v[s] for v in pulls if s in v]) for s in sorted({s for v in pulls for s in v})}
        if "least" in NEED[w]:
            out["least"][w] = {c: [study.summary({g["name"]: g["least"][c] for g in rows if g["seed"] == s and old(g)}) for s in sorted({g["seed"] for g in rows})] for c in LEAST}
        if "typical" not in NEED[w]:
            continue
        out["typical"][w] = {lab: {k: np.mean([g["typical"][k] for g in rows if pick(g["name"])]) for k in rows[0]["typical"]}
                             for lab, pick in (("circling, 2008", lambda n: n[:2] == "ff" and n[2].isdigit()), ("homing, 2008", lambda n: n[:2] == "hf"), ("circling, newer", lambda n: n[2] in "ABC"))}
        out["rule"][w] = {}
        for lab, pick in (("circling, 2008", lambda n: n[:2] == "ff" and n[2].isdigit()), ("homing, 2008", lambda n: n[:2] == "hf"), ("circling, newer", lambda n: n[2] in "ABC")):
            q = np.concatenate([g["rule"] for g in rows if pick(g["name"])])
            out["rule"][w][lab] = dict(r=np.corrcoef(q.T)[0, 1], slope=(q[:, 0] * q[:, 1]).sum() / (q[:, 0] ** 2).sum(), n=len(q))
    common.write("checks.json", out)
    for w in out["pull"]:
        print(w, "pull with lead, with position, spread, median spread, share of the strongest, median pull, flights with pull <= 0:")
        for s, v in out["pull"][w].items():
            print("    ", s, np.round(v, 2))
    for w in out["least"]:
        for c in LEAST:
            q = out["least"][w][c]
            print(f"{w:15s} least correlation {c}: ", {k: round(float(np.nanmean([x[k] for x in q])), 3) for k in ("links", "directed", "delay", "loop_flights", "passed", "share", "lead_front", "between")})
    for w in out["typical"]:
        print(w, {a: {k: round(float(v), 3) for k, v in b.items()} for a, b in out["typical"][w].items()}, {a: {k: round(float(v), 3) for k, v in b.items()} for a, b in out["rule"][w].items()})
    for w in ("all", "one"):
        q = [x for x in alone if x["who"] == w]
        print("private turns by", w, ": turning wanted / reached", np.round(np.median([x["turning"] for x in q], 0), 3), " spread of headings real / needed", np.round(np.median([x["spread"] for x in q], 0), 3),
              " first ahead of second (s)", np.round(np.nanquantile([x["gap"] for x in q], [0, 0.5, 1]), 2))
