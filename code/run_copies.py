"""Step 2. Repeat both pigeon studies on copies in which we know who leads.

python run_copies.py                          all kinds of copies (about 15 minutes with 5 workers)
python run_copies.py "equals" "leader"        only these kinds; the others are kept from the last run"""
import os
import sys

import common
import numpy as np
import study

FLIGHTS = None
REPEATS = {"equals": 100, "speeds": 10, "equals, fast": 20, "hierarchy, cue": 20, "tree": 20, "two levels": 20}       # 40 for all other kinds


def one(job):
    global FLIGHTS
    kind, seed, k = job
    if FLIGHTS is None:
        FLIGHTS = common.load("flights.pkl")[0]
    fl = FLIGHTS[k]
    names = sorted({b for f in FLIGHTS for b in f.ids})
    trait, order = study.nature(np.random.default_rng([77, seed]), names)
    f = study.copy(fl, kind, seed, trait, order)
    r = study.look(f, fl.mask, fl.birds, fl.newer, tries=0 if fl.newer else 1000)
    r["spread"], r["tau_lead"] = study.turning.spread(f, fl.mask), study.corr(-f["tau"], r["lead"])
    r["tau"], r["first"] = f["tau"], f["top"] if "top" in f else next((fl.ids.index(b) for b in order if b in fl.ids), None)
    if seed:                                              # keep the full tables of the first repeat only
        for x in ("fine", "grid", "top"):
            r.pop(x)
    return kind, seed, fl.name, r


def place(v, i):
    """Place of bird i when the birds are put in order of v (1 = highest)."""
    return float((v > v[i]).sum() + 1) if np.isfinite(v[i]) else np.nan


def table(got):
    rows = []
    for s in sorted({g[1] for g in got}):
        res = {g[2]: g[3] for g in got if g[1] == s}
        old = {k: v for k, v in res.items() if k[2].isdigit()}
        new = {k: v for k, v in res.items() if k not in old}
        test = [v for v in res.values() if "pull" in v]
        sm = study.summary(new)
        rows.append(study.summary(old) | {"new_" + k: v for k, v in sm.items()} | dict(
            pull_lead=np.nanmean([v["pull_lead"] for v in test]), pull_front=np.nanmean([v["pull_front"] for v in test]),
            pull_spread=np.nanmean([v["pull_spread"] for v in test]), spread=np.mean([v["spread"] for v in res.values()]),
            tau_lead=np.nanmean([v["tau_lead"] for v in res.values()]),
            between_free08=study.between_flights([v for k, v in res.items() if k[:2] == "ff" and k in old]),
            between_home=study.between_flights([v for k, v in res.items() if k[:2] == "hf"]),
            between_new=np.mean([study.between_flights([v for k, v in res.items() if k[2] == x]) for x in "ABC"]),
            place_lead=np.nanmean([place(v["lead"], v["first"]) for v in res.values()]),
            birds=np.mean([len(v["lead"]) for v in res.values()])))
    return rows


if __name__ == "__main__":
    common.low_priority()
    kinds = sys.argv[1:] or study.KINDS
    flights = common.load("flights.pkl")[0]
    one(("equals", 0, 0))
    out = common.read("copies.json") if os.path.exists(common.path("copies.json")) else {}
    for kind in kinds:
        got = common.run(one, [(kind, s, k) for s in range(REPEATS.get(kind, 40)) for k in range(len(flights))], 6, kind)
        common.keep("copies_" + kind.replace(", ", "_").replace(" ", "_") + ".pkl", got)
        out[kind] = table(got)
        print(kind, len(out[kind]), {k: round(float(np.nanmean([r[k] for r in out[kind]])), 3) for k in out[kind][0]}, flush=True)
        common.write("copies.json", {k: out[k] for k in study.KINDS if k in out})
