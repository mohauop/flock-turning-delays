"""Step 10. One more attempt to see influence in the recordings.

Shared cues act while the flock turns. If pull only shows who reacts quickly to them, its link with the lead should fade on
straight stretches. If pull shows influence, the link should stay.

Every flight is cut into a quiet and a busy half of equal length, by how fast the flock turns (averaged over a few seconds).
Pull is measured in each half with the settings that were fixed before. Copies are treated in the same way.

Then the flight is cut into pieces of two minutes, one after the other. If one bird decided everything, but not the same bird
all the time, pull would be spread over several birds in the whole flight and piled up on one bird in most of the pieces.

    python run_quiet.py <pigeons.npz>"""
import sys

import common
import numpy as np
import delays
import influence
import pigeons
import study
import turning
from scipy.ndimage import gaussian_filter1d

KINDS = ("equals", "equals, varied", "equals, prompt", "leader", "hierarchy")
REPEATS = 6
WINDOW = 3.0                                                       # s, over which the turning is averaged
PIECE = 120.0                                                      # s of usable flight in one piece


def halves(f, group, birds, newer):
    a = delays.analyse(dict(f, good=group), 2.0)
    lead = delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0][birds]
    front = study.ahead(f, group)[birds]
    h, ok = influence.courses(f, group, birds, 0.35 if newer else 0.0)
    busy = gaussian_filter1d(turning.along(f, group) ** 2, WINDOW / f["dt"])
    middle = np.median(busy[ok])
    out = {}
    for name, part in (("all", ok), ("quiet", ok & (busy < middle)), ("busy", ok & (busy >= middle))):
        r = influence.pull(h, part, f["dt"])
        p = r["pull"]
        out[name] = dict(pull=p / np.abs(p).sum(), lead=study.corr(p, lead), front=study.corr(p, front), spread=float(p.std() / p.mean()), minutes=r["minutes"],
                         turning=float(np.sqrt(busy[part].mean())))
    label = np.where(ok, (np.cumsum(ok) - 1) // int(PIECE / f["dt"]), -1)
    pieces = [influence.pull(h, label == k, f["dt"])["pull"] for k in range(int(ok.sum() * f["dt"] / PIECE))]
    out["pieces"] = dict(spread=float(np.median([p.std() / p.mean() for p in pieces])), number=len(pieces),
                         top=float(np.median([p.max() / np.abs(p).sum() for p in pieces])))
    out["all"]["top"] = float(out["all"].pop("pull").max()) if "pull" in out["all"] else np.nan
    return out


def one(job):
    what, k, seed, file = job
    fl = common.load("flights.pkl")[0][k]
    if what == "real":
        f = pigeons.load(file)[fl.name]
        group = turning.main_group(f)
    else:
        flights = common.load("flights.pkl")[0]
        trait, order = study.nature(np.random.default_rng([78, seed]), sorted({b for q in flights for b in q.ids}))
        f, group = study.copy(fl, what, 700 + seed, trait, order), fl.mask
    return what, fl.name, seed, halves(f, group, fl.birds, fl.newer)


if __name__ == "__main__":
    common.low_priority()
    use = [k for k, f in enumerate(common.load("flights.pkl")[0]) if f.birds is not None]
    jobs = [("real", k, 0, sys.argv[1]) for k in use] + [(w, k, s, "") for s in range(REPEATS) for w in KINDS for k in use]
    got = common.run(one, jobs, 3, "quiet and busy halves")
    out = {}
    for what in ("real",) + KINDS:
        rows = [g for g in got if g[0] == what]
        out[what] = {}
        for half in ("all", "quiet", "busy"):
            for key in ("lead", "front", "spread", "minutes", "turning"):
                table = np.array([[next(g[3][half][key] for g in rows if g[1] == n and g[2] == s) for n in sorted({g[1] for g in rows})]
                                  for s in sorted({g[2] for g in rows})], float)               # repeated studies x flights
                out[what][f"{half} {key}"] = table
        for part, key in (("pieces", "spread"), ("pieces", "top"), ("pieces", "number"), ("all", "top")):
            out[what][f"{part} {key}"] = np.array([[next(g[3][part][key] for g in rows if g[1] == n and g[2] == s) for n in sorted({g[1] for g in rows})]
                                                   for s in sorted({g[2] for g in rows})], float)
    common.write("quiet.json", out)
    for what, v in out.items():
        print(f"{what:15s}", " | ".join(f"{half}: pull with lead {np.nanmean(v[half + ' lead']):+.2f} (studies {np.nanmin(np.nanmean(v[half + ' lead'], 1)):+.2f} to {np.nanmax(np.nanmean(v[half + ' lead'], 1)):+.2f}),"
                                         f" front {np.nanmean(v[half + ' front']):+.2f}, spread {np.nanmean(v[half + ' spread']):.2f}, turning {np.nanmean(v[half + ' turning']):.2f}, {np.nanmean(v[half + ' minutes']):.1f} min"
                                         for half in ("all", "quiet", "busy")))
        print(f"{what:15s} pieces of two minutes: spread {np.nanmean(v['pieces spread']):.2f} (flights {np.nanmin(v['pieces spread']):.2f} to {np.nanmax(v['pieces spread']):.2f}), "
              f"share of the strongest bird {np.nanmean(v['pieces top']):.2f}, in the whole flight {np.nanmean(v['all top']):.2f}; {np.nanmean(v['pieces number']):.1f} pieces")
    r = {h: out["real"][h + " lead"][0] for h in ("all", "quiet", "busy")}
    print("real flights, standard error:", {h: round(float(np.nanstd(v, ddof=1) / np.isfinite(v).sum() ** 0.5), 3) for h, v in r.items()},
          " quiet minus busy %.3f +- %.3f" % (np.nanmean(r["quiet"] - r["busy"]), np.nanstd(r["quiet"] - r["busy"], ddof=1) / len(r["busy"]) ** 0.5))
