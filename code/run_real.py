"""Step 1. Analyse the 30 real flights and tune the copies to them.     python run_real.py <pigeons.npz>"""
import sys

import common
import delays
import numpy as np
import pigeons
import study
import turning


def one(job):
    name, file = job
    f = pigeons.load(file)[name]
    group = turning.main_group(f)
    fl = study.Flight(name, f, group)
    return fl, study.look(f, group, fl.birds, fl.newer, tries=10000, repeats=500)


if __name__ == "__main__":
    common.low_priority()
    names = list(pigeons.load(sys.argv[1]))
    first, _ = one((names[0], sys.argv[1]))                   # compiles everything once
    study.calibrate(first, 1, 1)
    got = common.run(one, [(k, sys.argv[1]) for k in names], note="real flights")
    flights = common.run(study.calibrate, [g[0] for g in got], note="tuning the copies")
    look = {g[0].name: g[1] for g in got}
    common.keep("flights.pkl", (flights, look))
    old = {k: v for k, v in look.items() if k[2].isdigit()}
    out = dict(old=study.summary(old), newer=study.summary({k: v for k, v in look.items() if k not in old}),
               flights={k: {x: v[x] for x in ("links", "nodes", "loops", "p", "share", "lead_front")} for k, v in look.items()})
    for lab, pre in (("free08", "ff"), ("home", "hf")):
        out["between_" + lab] = study.between_flights([v for k, v in old.items() if k.startswith(pre)])
    for s in "ABC":
        out["between_" + s] = study.between_flights([v for k, v in look.items() if k[2] == s])
    out["pull"] = {k: {x: v[x] for x in ("pull_spread", "pull_lead", "pull_front", "minutes")} | {"birds": len(v["pull"])}
                   for k, v in look.items() if "pull" in v}
    common.write("real.json", out)
    for k in ("old", "newer"):
        print(k, {a: round(b, 3) for a, b in out[k].items()})
    q = np.array([[v["pull_lead"], v["pull_front"], v["pull_spread"]] for v in out["pull"].values()])
    print("pull:", len(q), "flights, r with lead %.3f +- %.3f, with position %.3f +- %.3f, spread %.3f" % (
        q[:, 0].mean(), q[:, 0].std(ddof=1) / len(q) ** .5, q[:, 1].mean(), q[:, 1].std(ddof=1) / len(q) ** .5, q[:, 2].mean()))
