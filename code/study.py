"""Copies of the real flights in which we know who leads: nobody, unless we say so.

Every copy has the same number of birds, the same birds missing at the same times, the same turns, the same spread of
headings and the same recording and smoothing as the real flight. Its analysis is the same code, too.
"""
import numpy as np

import delays
import flock
import influence
import turning

STEP = 0.02                      # s, simulation step
RATE = 2.5                       # 1/s, how fast a bird turns towards the direction it follows
QUICK = 0.15                     # s, reaction time of the quickest bird
GPS = 0.07                       # m, random error of one GPS fix (from the fast wobble in the real records)
KEEP_ORDER = 0.5                 # share of a bird's slowness that it keeps from flight to flight
RULES = dict(own_time=0.5, cohesion=0.2, reach=10.0, catch_up=0.08, relax=2.0)

KINDS = ("same", "equals", "speeds", "equals, prompt", "equals, varied", "equals, fast", "front", "leader", "slow leader",
         "hierarchy", "hierarchy, cue", "tree", "two levels")
STRICT = KINDS[-4:]              # flocks in which one bird decides everything
#   same             all birds identical
#   equals           birds differ in reaction time only; all have the same influence
#   speeds           all have the same influence and the same reaction time, but some like to fly faster, so they get in
#                    front, and the turns belong to places on the route: who is ahead gets there first
#   equals, prompt   as equals, but a cue from outside reaches all birds at the same moment
#   equals, varied   as equals, but the birds also differ in restlessness, preferred speed and quality of their GPS
#   equals, fast     as equals, but quick birds also like to fly faster, by as much as keeps each bird ahead by its lead
#                    times the speed when the flock flies straight
#   front            as equals, but birds mostly watch those ahead of them (birds in front really have more influence)
#   leader           all birds identical, except that one of them gets half of everybody's attention
#   slow leader      as leader, but the leader reacts half a second later than the others
#   hierarchy        the first bird makes all the turns of the real flock and watches nobody; every other bird follows the
#                    birds above it, all alike. Birds also differ in restlessness, preferred speed and quality of their GPS
#   hierarchy, cue   as hierarchy, but the cue from outside also reaches all the others, each with its own delay
#   tree             as hierarchy, but every bird follows only one of the birds above it
#   two levels       as hierarchy, but every bird follows the first bird directly, each with its own delay


class Flight:
    """What a copy needs to know about a real flight."""

    def __init__(self, name, f, group):
        speed = np.hypot(f["vx"], f["vy"])
        busy = np.convolve(group.sum(0) >= 2, np.ones(int(4 / f["dt"]) + 1), "same") > 0
        self.name, self.ids, self.dt = name, f["ids"], f["dt"]
        self.newer = not name[2].isdigit()                          # 10 Hz records, lightly smoothed
        self.smooth = 0.2 if self.newer else 0.4
        self.turn = turning.along(f, group)[busy]
        self.mask = group[:, busy]
        self.speed = float(np.median(speed[group]))
        self.spread = turning.spread(f, group)
        a = delays.analyse(dict(f, good=group), 2.0)
        lead = delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0]
        self.lead = lead
        self.lead_sd = float(np.nanstd(lead))
        self.birds = influence.together(f, group)                   # birds for the pull test (None: too few minutes)
        self.own = 0.5 * self.spread / 0.119                        # first guess, improved by calibrate()
        self.slow = max(self.lead_sd / 0.8, 0.02)
        self.fast = 1.9 * self.lead_sd                              # m/s, spread of preferred speeds (kind "speeds")
        self.strict = {}                                            # response time and restlessness for the strict hierarchies


def nature(rng, names):
    """What stays with a bird from flight to flight: how slow it is. Also an order that says who is the leader."""
    return {b: rng.standard_normal() for b in names}, list(rng.permutation(names))


def copy(fl, kind, seed, trait=None, order=None, tau=None):
    if kind in STRICT:
        return ranked(fl, kind, seed, trait)
    rng = np.random.default_rng([seed, sum(map(ord, fl.name)) * 7 + len(fl.name)])
    n = len(fl.ids)
    trait = trait or {b: rng.standard_normal() for b in fl.ids}
    z = np.array([np.sqrt(KEEP_ORDER) * trait[b] + np.sqrt(1 - KEEP_ORDER) * rng.standard_normal() for b in fl.ids])
    if tau is None:
        tau = QUICK + fl.slow * (z - z.min()) if kind not in ("same", "speeds", "leader", "slow leader") else np.full(n, 0.3)
    w = flock.equal(n)
    if kind in ("leader", "slow leader"):
        who = next((fl.ids.index(b) for b in (order or list(rng.permutation(fl.ids))) if b in fl.ids))
        w = flock.leader(n, 0.5, who)
        tau[who] += 0.5 if kind == "slow leader" else 0.0
    own, pref, gps = np.full(n, fl.own), np.full(n, fl.speed), np.full(n, GPS)
    if kind == "speeds":
        pref = pref + fl.fast * (z - z.mean())
    if kind == "equals, varied":
        own = own * rng.uniform(0.5, 1.5, n)
        pref = pref + 0.5 * rng.standard_normal(n)
        gps = np.minimum(GPS * np.exp(rng.standard_normal(n)), 0.6)
    if kind == "equals, fast":                                      # straight flight: ahead = (pref - speed) / (relax * catch_up)
        pref = pref - fl.speed * RULES["relax"] * RULES["catch_up"] * (tau - tau.mean())
    keep = int(round(fl.dt / STEP))
    steps = len(fl.turn) * keep
    cue = np.interp(np.arange(steps) * STEP, np.arange(len(fl.turn)) * fl.dt, fl.turn) * (1 + RATE * tau.mean())
    late = None if kind == "equals, prompt" else tau
    raw = flock.fly(w, np.full(n, RATE), tau, pref, own, RULES["own_time"], cue,
                    RULES["cohesion"], RULES["reach"], RULES["catch_up"], RULES["relax"],
                    0.8 * min(fl.spread / 0.119, 1.0), steps, STEP, keep, int(rng.integers(1 << 30)),
                    behind=0.1 if kind == "front" else 1.0, late=late, place=1.0 if kind == "speeds" else 0.0)
    f = flock.as_gps(raw[0], raw[1], fl.dt, gps[:, None], fl.smooth, int(rng.integers(1 << 30)))
    f["ids"], f["good"], f["tau"] = fl.ids, fl.mask, tau
    return f


def ranked(fl, kind, seed, trait=None):
    """A strict hierarchy. Birds have an order; each follows only birds above it, so that in the end the first one decides."""
    rng = np.random.default_rng([seed, sum(map(ord, fl.name)) * 7 + len(fl.name), 5])
    n = len(fl.ids)
    trait = trait or {b: rng.standard_normal() for b in fl.ids}
    order = np.argsort([np.sqrt(KEEP_ORDER) * trait[b] + np.sqrt(1 - KEEP_ORDER) * rng.standard_normal() for b in fl.ids])
    top, (response, own) = order[0], fl.strict[kind]
    r = response * rng.uniform(0.5, 1.5, n)                         # response times: half of it waiting, half of it turning
    if kind == "two levels":                                        # delays spread more evenly, in the order of the birds
        r[order[1:]] = np.sort(response * 0.2 + 1.6 * (r[order[1:]] - response * 0.5))
    r[top] = 0.0
    w, lag = np.zeros((n, n)), np.zeros(n)
    for k in range(1, n):
        above = order[[rng.integers(0, k)]] if kind == "tree" else order[:1] if kind == "two levels" else order[:k]
        w[order[k], above] = 1 / len(above)
        lag[order[k]] = lag[above].mean() + r[order[k]]
    half = np.maximum(r, 0.04) / 2
    own = own * rng.uniform(0.5, 1.5, n)
    own[top] = 0.0
    # the preferred speed holds a bird behind those it follows by the distance that belongs to its response time
    pref = fl.speed * (1 - RULES["relax"] * RULES["catch_up"] * r) + 0.5 * rng.standard_normal(n)
    gps = np.minimum(GPS * np.exp(rng.standard_normal(n)), 0.6)
    late = half.copy() if kind == "hierarchy, cue" else np.full(n, 1e9)             # 1e9: this bird never gets the cue
    late[top] = 0.0
    keep = int(round(fl.dt / STEP))
    steps = len(fl.turn) * keep
    cue = np.interp(np.arange(steps) * STEP, np.arange(len(fl.turn)) * fl.dt, fl.turn)
    cue[0] = 0.0                                                    # what a bird sees that never gets the cue
    raw = flock.fly(w, 1 / half, half, pref, own, RULES["own_time"], cue, RULES["cohesion"], RULES["reach"], RULES["catch_up"], RULES["relax"],
                    0.8 * min(fl.spread / 0.119, 1.0), steps, STEP, keep, int(rng.integers(1 << 30)), late=late)
    f = flock.as_gps(raw[0], raw[1], fl.dt, gps[:, None], fl.smooth, int(rng.integers(1 << 30)))
    f["ids"], f["good"], f["tau"], f["top"] = fl.ids, fl.mask, lag, int(top)
    return f


def calibrate(fl, rounds=3, repeats=3, speeds=True):
    """Set the birds' own restlessness and slowness so that the copies have the real spread of headings and of leads."""
    for k in range(rounds):
        s, d = [], []
        for r in range(repeats):
            f = copy(fl, "equals", 900 + 10 * k + r)
            a = delays.analyse(f, 2.0)
            s.append(turning.spread(f, fl.mask))
            d.append(np.nanstd(delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0]))
        fl.own = float(np.clip(fl.own * fl.spread / np.mean(s), 0.02, 3.0))
        fl.slow = float(np.clip(fl.slow * fl.lead_sd / np.mean(d), 0.01, 2.0))
    return calibrate_strict(calibrate_speeds(fl, rounds, repeats), rounds, repeats) if speeds else fl


def calibrate_speeds(fl, rounds=3, repeats=3):
    """The same for the flocks in which birds differ in preferred speed."""
    fl.fast = 1.9 * fl.lead_sd
    for k in range(rounds):
        d = []
        for r in range(repeats):
            a = delays.analyse(copy(fl, "speeds", 900 + 10 * k + r), 2.0)
            d.append(np.nanstd(delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0]))
        fl.fast = float(np.clip(fl.fast * fl.lead_sd / np.mean(d), 0.02, 1.5))      # more would not be realistic
    return fl


def calibrate_strict(fl, rounds=3, repeats=3, kinds=STRICT):
    """The same for the strict hierarchies: response time and restlessness."""
    fl.strict = {k: v for k, v in fl.strict.items() if k not in kinds}
    for kind in kinds:
        response, own = (2.0 if kind == "hierarchy, cue" else 1.0) * fl.lead_sd, 3.0 * fl.own
        for k in range(rounds):
            fl.strict[kind] = (response, own)
            s, d = [], []
            for r in range(repeats):
                f = copy(fl, kind, 900 + 10 * k + r)
                a = delays.analyse(f, 2.0)
                s.append(turning.spread(f, fl.mask))
                d.append(np.nanstd(delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0]))
            own = float(np.clip(own * fl.spread / np.mean(s), 0.02, 12.0))
            response = float(np.clip(response * fl.lead_sd / np.mean(d), 0.02, 2.0))
        fl.strict[kind] = (response, own)
    return fl


def ahead(f, group):
    """Mean distance (m) of each bird ahead of the middle of its group, along the group's direction."""
    speed = np.maximum(np.hypot(f["vx"], f["vy"]), 1e-9)
    hx, hy = np.where(group, f["vx"] / speed, 0).sum(0), np.where(group, f["vy"] / speed, 0).sum(0)
    size, count = np.maximum(np.hypot(hx, hy), 1e-9), group.sum(0)
    mx, my = (np.where(group, f[k], 0).sum(0) / np.maximum(count, 1) for k in ("x", "y"))
    d = np.where(group & (count >= 3), ((f["x"] - mx) * hx + (f["y"] - my) * hy) / size, np.nan)
    with np.errstate(all="ignore"):
        return np.array([np.nanmean(a) if np.isfinite(a).sum() > 100 else np.nan for a in d])


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 and a[m].std() > 0 and b[m].std() > 0 else np.nan


def look(f, group, birds, newer, least=0.5, tries=1000, repeats=0):
    """Everything we report about one flight, real or copied."""
    a = delays.analyse(dict(f, good=group), 2.0)
    use = np.nan_to_num(a["top"]) > least
    net = delays.describe(delays.links(a["grid"], a["top"], least), tries)
    lead, share = delays.ranking(a["fine"], use)
    front = ahead(f, group)
    up = np.triu_indices(len(use), 1)
    arrow = np.abs(a["grid"][up][use[up] & (a["grid"][up] != 0)])
    out = dict(ids=f["ids"], links=net["links"], nodes=net["nodes"], loops=net["loops"], p=net["p"], share=share,
               pairs=int(np.isfinite(a["top"][up]).sum()), arrow=arrow, lead=lead, front=front,
               lead_front=corr(lead, front), fine=a["fine"], grid=a["grid"], top=a["top"])
    if birds is not None:
        h, ok = influence.courses(f, group, birds, 0.35 if newer else 0.0)
        r = influence.pull(h, ok, f["dt"], repeats=repeats)
        p = r["pull"]
        out.update(pull=p, minutes=r["minutes"], pull_spread=float(p.std() / p.mean()),
                   pull_lead=corr(p, lead[birds]), pull_front=corr(p, front[birds]))
        if repeats:
            out["pull_repeats"] = r["repeats"]
    return out


def between_flights(rows):
    """Mean correlation of the leads of the same birds in two different flights."""
    r = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            both = [x for x in a["ids"] if x in b["ids"]]
            u = np.array([a["lead"][a["ids"].index(x)] for x in both])
            v = np.array([b["lead"][b["ids"].index(x)] for x in both])
            if (np.isfinite(u) & np.isfinite(v)).sum() >= 5:
                r.append(corr(u, v))
    return float(np.nanmean(r)) if r else np.nan


def summary(res):
    """The evidence of the 2010 paper, as numbers. `res` maps flight name to look()."""
    r = list(res.values())
    arrow = np.concatenate([x["arrow"] for x in r])
    tested = [x["p"] for x in r if np.isfinite(x["p"])]
    return dict(links=int(sum(x["links"] for x in r)), directed=len(arrow) / sum(x["pairs"] for x in r),
                delay=float(arrow.mean()) if len(arrow) else np.nan,
                delay_sd=float(arrow.std()) if len(arrow) else np.nan,
                loop_flights=int(sum(x["loops"] > 0 for x in r)), tested=len(tested),
                passed=float(np.mean(np.array(tested) < 0.05)) if tested else np.nan,
                share=float(np.nanmean([x["share"] for x in r])),
                lead_front=float(np.nanmean([x["lead_front"] for x in r])), between=between_flights(r))
