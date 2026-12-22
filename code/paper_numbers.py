"""Collect every number that the paper quotes from results/ and write them as LaTeX commands to paper/numbers.tex, so that
the text cannot drift away from the results.     python paper_numbers.py"""
import os
import re

import common
import numpy as np

PAPER = os.path.join(os.path.dirname(common.RESULTS), "paper")
OUT = {}


def put(name, value, form="{:.2f}"):
    assert re.fullmatch("[A-Za-z]+", name), name
    text = (value if isinstance(value, str) else form.format(value)).replace("%", "\\%")
    text = re.sub(r"(?<![\w.-])-(0(?:\.0+)?)(?![\d.])", r"\1", text)    # no "minus zero", also not inside a range
    OUT[name] = re.sub(r"(?<![\w.-])-(?=\d)", lambda m: "\\ensuremath{-}", text)


def span(v, form="{:.2f}", mark="--"):
    v = np.array([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    lo, hi = np.quantile(v, [0.025, 0.975])
    return (form + " to " + form).format(lo, hi) if lo < 0 else (form + mark + form).format(lo, hi)


def clean(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    return v[np.isfinite(v)]


def mean(rows, key):
    """Mean over repeated studies; nan where a kind of copy has not been run or the value does not exist."""
    v = clean([x[key] for x in rows or []])
    return v.mean() if len(v) else np.nan


# ---- the flights
flights, look = common.load("flights.pkl")
put("Flights", len(flights), "{}")
put("Hours", sum((f.mask.sum(0) >= 2).sum() * f.dt for f in flights) / 3600, "{:.1f}")
real = common.read("real.json")
r = clean([v["pull_lead"] for v in real["pull"].values()])
put("PullFlights", len(r), "{}")
put("PullLead", r.mean())
put("PullLeadSE", r.std(ddof=1) / len(r) ** 0.5)
q = clean([v["pull_front"] for v in real["pull"].values()])
put("PullFront", q.mean())
put("PullFrontSE", q.std(ddof=1) / len(q) ** 0.5)
q = clean([v["pull_spread"] for v in real["pull"].values()])
put("PullSpread", q.mean())
put("PullSpreadSE", q.std(ddof=1) / len(q) ** 0.5)
put("PullSpreadLeast", q.min())
put("PullSpreadMost", q.max())
put("PullSpreadHigh", int((q > 0.7).sum()), "{}")
put("EqualPart", 100 * np.mean([1 / v["birds"] for v in real["pull"].values()]), "{:.0f}")

# response time at which independent turns of equal birds give the real alignment: spread = turning * sqrt(N) * r * (1 - 1/N)^1.5
need = [f.spread / (f.turn[f.mask.sum(0) >= 2].std() * len(f.ids) ** 0.5 * (1 - 1 / len(f.ids)) ** 1.5) for f in flights]
put("NeedResponse", np.median(need), "{:.1f}")
put("NeedResponseMax", max(need), "{:.1f}")

# how far the first bird is ahead of the second: one bird that starts all turns would be a whole response time ahead
gap = [np.diff(np.sort(f.lead[np.isfinite(f.lead)])[-2:])[0] for f in flights]
put("FirstGap", np.median(gap))
put("FirstGapBig", int(np.sum(np.array(gap) > 0.3)), "{}")

# ---- a delay is a distance
d = common.read("distance.json")
dots = np.concatenate([np.array(v["pairs"], float)[:, :2] for name, v in d["dots"].items() if name.startswith("50|")])
put("DotsN", f"{len(dots):,}")
put("DotsOut", int(((np.abs(dots[:, 1]) > 1.4) | (dots[:, 0] < -1.4) | (dots[:, 0] > 1.9)).sum()), "{}")         # frame of Fig. 1b
d = d["tests"]
for lab, g in (("Old", "circling flights, 2008"), ("New", "circling flights, newer"), ("Home", "homing flights, 2008")):
    for test, short in (("distance / speed", "Dist"), ("same pair, minute by minute", "Same"), ("full geometry", "Full")):
        x = next(t for t in d if t["near"] == 50 and t["group"] == g and t["test"] == test)
        put(short + "R" + lab, x["r"])
        put(short + "RCI" + lab, f"{x['low'][0]:.2f}--{x['high'][0]:.2f}")
        put(short + "Slope" + lab, x["slope"])
        put(short + "SlopeCI" + lab, f"{x['low'][1]:.2f}--{x['high'][1]:.2f}")
        put(short + "N" + lab, f"{x['n']:,}")

# ---- the lag equation
t = common.read("theory.json")
put("Formula", len(t["formula"]), "{}")
for start, short in (("together", "Together"), ("alone", "Alone"), ("one bird", "One")):
    per = []
    for net in ("all alike", "one leader", "random", "ring"):
        for m in (5.0, 20.0):
            s = [x for x in t["formula"] if x["start"] == start and x["net"] == net and x["memory"] == m]
            a, b = np.concatenate([np.array(x["theory"], float) for x in s]), np.concatenate([np.array(x["measured"], float) for x in s])
            ok = np.isfinite(b) & (np.abs(a) < 4.8)
            per.append(np.corrcoef(a[ok], b[ok])[0, 1])
    put("Lag" + short, f"{min(per):.2f}--{max(per):.2f}")
put("LoopEqual", sum(x["loops"] > 0 for x in t["formula"] if x["net"] == "all alike"), "{}")
put("LoopEqualN", sum(x["net"] == "all alike" for x in t["formula"]), "{}")
put("LoopAny", sum(x["loops"] > 0 for x in t["formula"]), "{}")
put("LoopRing", sum(x["loops"] > 0 for x in t["formula"] if x["net"] == "ring" and x["start"] == "alone" and x["memory"] == 5.0), "{}")

# ---- flocks of equals with the ranking of a real flight
k = common.read("ranks.json")
put("RankR", np.mean([x["r_lead"] for x in k]), "{:.3f}")
put("RankRMin", min(x["r_lead"] for x in k))
put("RankSingle", np.mean([x["r_single"] for x in k]))
put("SameWay", 100 * np.average([x["same_way"] for x in k], weights=[x["arrows"] for x in k]), "{:.0f}")
put("SameWayMedian", 100 * np.median([x["same_way"] for x in k]), "{:.0f}")
put("SameWayMin", 100 * min(x["same_way"] for x in k), "{:.0f}")
put("Arrows", f"{sum(x['arrows'] for x in k):,}")
put("ExampleSame", 100 * next(x["same_way"] for x in k if x["name"] == "hf4"), "{:.0f}")
gap = np.array([max(x["tau"]) - min(x["tau"]) for x in k])
put("TauSpread", np.median(gap), "{:.1f}")
put("TauSpreadMax", gap.max(), "{:.1f}")
put("TauOverOne", int((gap > 1).sum()), "{}")

# ---- repeated studies
c = common.read("copies.json")
KIND = {"same": "Same", "equals": "Equal", "speeds": "Speeds", "equals, prompt": "Prompt", "equals, varied": "Varied", "equals, fast": "Fast", "front": "Front", "leader": "Leader", "slow leader": "Slow",
        "hierarchy": "Strict", "hierarchy, cue": "StrictCue", "tree": "Tree", "two levels": "Star"}
rows = (("links", "{:.0f}"), ("directed", "{:.2f}"), ("delay", "{:.2f}"), ("delay_sd", "{:.2f}"), ("loop_flights", "{:.2f}"), ("tested", "{:.1f}"), ("passed", "{:.0%}"), ("share", "{:.2f}"),
        ("lead_front", "{:.2f}"), ("between_free08", "{:.2f}"), ("between_home", "{:.2f}"), ("between_new", "{:.2f}"), ("pull_lead", "{:.2f}"), ("pull_front", "{:.2f}"), ("pull_spread", "{:.2f}"),
        ("new_links", "{:.0f}"), ("new_directed", "{:.2f}"), ("new_delay", "{:.2f}"), ("new_loop_flights", "{:.2f}"), ("new_share", "{:.2f}"), ("new_lead_front", "{:.2f}"), ("place_lead", "{:.1f}"), ("birds", "{:.1f}"))
for kind, short in KIND.items():
    if kind not in c:
        continue
    for key, form in rows:
        v = clean([x[key] for x in c[kind]])
        name = short + "".join(w.capitalize() for w in key.split("_")).replace("08", "")
        put(name, float(v.mean()) if len(v) else "--", form)
        put(name + "CI", span(v, "{:.0f}" if "loop" in key else form) if len(v) else "--")
        if "directed" in key and len(v):
            put(name + "Pct", 100 * v.mean(), "{:.0f}")
    got = common.load("copies_" + kind.replace(", ", "_").replace(" ", "_") + ".pkl")
    put(short + "LoopN", sum(g[3]["loops"] > 0 for g in got), "{}")
    put(short + "FlightsN", f"{len(got):,}")
    put(short + "Studies", len(c[kind]), "{}")
for key, form in rows:
    for src, lab in (("old", "RealOld"), ("newer", "RealNew")):
        x = real[src].get(key)
        if x is not None:
            put(lab + "".join(w.capitalize() for w in key.split("_")), x, "{:.0f}" if key in ("loop_flights", "tested") else form)
            if key == "directed":
                put(lab + "DirectedPct", 100 * x, "{:.0f}")
if "leader" in c:
    lead = [(g[3]["lead"], g[3]["first"]) for g in common.load("copies_leader.pkl")]
    put("LeaderGain", np.nanmean([v[i] - np.nanmean(np.delete(v, i)) for v, i in lead]))
if "slow leader" in c:
    lead = [(g[3]["lead"], g[3]["first"]) for g in common.load("copies_slow_leader.pkl")]
    put("SlowLastPct", 100 * np.mean([np.nanargmin(v) == i for v, i in lead]), "{:.0f}")
put("LeadSdOld", np.mean([f.lead_sd for f in flights if not f.newer]))
put("LeadSdNew", np.mean([f.lead_sd for f in flights if f.newer]))
put("RealBetweenFree", real["between_free08"])
put("RealBetweenHome", real["between_home"])
put("RealBetweenNew", np.mean([real["between_" + s] for s in "ABC"]))
put("RealOldPassed", sum(v["p"] is not None and v["p"] < 0.05 for n, v in real["flights"].items() if n[2].isdigit()), "{}")
put("RealNewPassed", sum(v["p"] is not None and v["p"] < 0.05 for n, v in real["flights"].items() if not n[2].isdigit()), "{}")

# ---- the order of the birds in circling and homing flights
if os.path.exists(common.path("orders.json")):
    g = common.read("orders.json")
    v = [x["free_home"]["r"] for x in g]
    put("OrderLow", min(v))
    put("OrderHigh", max(v))
    put("OrderPublished", next(x["published"]["r"] for x in g if x["near"] == 100 and x["delays"] == "time grid" and x["least"] == 0.99))

# ---- flocks with known leaders
g = common.read("leaders.json")
for kind, short in (("quick leader", "Quick"), ("slow leader", "SlowL"), ("unequal attention", "Uneven"), ("equals", "EqualL")):
    for late, when in ((False, "Once"), (True, "Late")):
        x = [v for v in g if v["kind"] == kind and v["late"] == late]
        for key, nm in (("by_lead", "Delay"), ("by_front", "Position"), ("by_pull", "Pull")):
            put(short + nm + when, clean([v[key] for v in x]).mean())
        put(short + "PlaceDelay" + when, np.mean([v["rank_lead"] for v in x]), "{:.1f}")
        put(short + "PlacePull" + when, np.mean([v["rank_pull"] for v in x]), "{:.1f}")
        put(short + "Truth" + when, np.mean([v["truth"][0] / np.mean(v["truth"][1:]) for v in x]), "{:.1f}")
put("LeaderFlocks", len([v for v in g if v["kind"] == "slow leader" and v["late"]]), "{}")

# ---- the push experiment: pieces of the record with m pushes per bird
if os.path.exists(common.path("push.json")):
    g = common.read("push.json")
    first = lambda rows, what, m: 100 * np.mean([np.nanargmax(np.array(v, float)) == 0 for x in rows for v in x[what][m]])
    for kind, short in (("slow leader", "PushSlow"), ("equals", "PushEqual")):
        for place, pl in (("homing", "Home"), ("circling", "Circle")):
            x = [v for v in g if v["kind"] == kind and v["place"] == place]
            for m, w in (("5", "Five"), ("10", "Ten"), ("20", "Twenty"), ("40", "Forty"), ("80", "Eighty")):
                put(short + pl + w, first(x, "push", m), "{:.0f}")
                put(short + pl + w + "Delay", first(x, "lead", m), "{:.0f}")
                put(short + pl + w + "Pull", first(x, "pull", m), "{:.0f}")
                put(short + pl + w + "Sure", 100 * np.mean(np.concatenate([v["p"][m] for v in x]) < 0.05), "{:.0f}")
            put(short + pl + "Noise", np.degrees(np.mean([v["noise"] for v in x])), "{:.0f}")
            put(short + pl + "First", np.mean([v["push"]["80"][0][0] for v in x]))
            put(short + pl + "Rest", np.mean([np.mean(v["push"]["80"][0][1:]) for v in x]))
            put(short + pl + "Lasting", np.mean([v["truth"][0] for v in x]))
            put(short + pl + "LastingRest", np.mean([np.mean(v["truth"][1:]) for v in x]))
    x = [v for v in g if v["kind"] == "equals"]
    put("PushFalse", 100 * np.mean(np.concatenate([np.array(v["p"][m]) for v in x for m in ("5", "10", "20", "40", "80")]) < 0.05), "{:.0f}")
    short = [np.array([v["push"]["80"][0] for v in y]).mean() / np.array([v["soon"] for v in y]).mean()
             for y in ([v for v in g if v["kind"] == a and v["place"] == b] for a in ("slow leader", "equals") for b in ("homing", "circling"))]
    put("PushShortMin", 100 * (1 - max(short)), "{:.0f}")                                 # how far the estimate falls short of the truth
    put("PushShortMax", 100 * (1 - min(short)), "{:.0f}")
    for lab, pick in (("BigTurnsHome", lambda n: n[:2] == "hf"), ("BigTurnsCircle", lambda n: n[:2] == "ff" and n[2].isdigit())):
        v = [np.sort(f.turn[f.mask.sum(0) >= 2] ** 2)[::-1] for f in flights if pick(f.name)]
        put(lab, 100 * np.mean([x[:len(x) // 20].sum() / x.sum() for x in v]), "{:.0f}")  # share of (squared) turning in 5% of the time
    put("PushFlocks", sum(v["kind"] == "slow leader" and v["place"] == "homing" for v in g), "{}")

# ---- flocks in which quick birds also fly faster: how much do the preferred speeds differ?
def faster():
    if not os.path.exists(common.path("copies_equals_fast.pkl")):
        return
    speed, sizes = {f.name: f.speed for f in common.load("flights.pkl")[0]}, {}
    for _, _, name, r in common.load("copies_equals_fast.pkl"):
        sizes.setdefault(name, []).append(0.16 * speed[name] * np.std(r["tau"], ddof=1))
    sizes = {k: np.mean(v) for k, v in sizes.items()}
    homing = [v for k, v in sizes.items() if k[:2] == "hf"]
    put("FastSpeed", np.median(list(sizes.values())), "{:.1f}")
    put("FastSpeedHomeMin", min(homing), "{:.1f}")
    put("FastSpeedHomeMax", max(homing), "{:.1f}")


# ---- quiet and busy halves
def halves():
    if not os.path.exists(common.path("quiet.json")):
        return
    q = common.read("quiet.json")
    for what, short in (("real", "Real"), ("equals", "Equal"), ("equals, varied", "Varied"), ("leader", "Leader")):
        quiet, busy = (np.array(q[what][h + " lead"], float).ravel() for h in ("quiet", "busy"))
        both = np.isfinite(quiet) & np.isfinite(busy)
        fall = (busy - quiet)[both]                                                       # one flight at a time
        put("Quiet" + short, quiet[both].mean())
        put("Busy" + short, busy[both].mean())
        put("Drop" + short, abs(fall.mean()))
        if what == "real":
            put("DropRealSE", fall.std(ddof=1) / len(fall) ** 0.5)


# ---- strict hierarchies: one bird decides everything
def strict():
    if "hierarchy" not in c:
        return
    for kind, short in (("hierarchy", "Strict"), ("hierarchy, cue", "StrictCue"), ("tree", "Tree"), ("two levels", "Star")):
        if kind not in c:
            continue
        got = [g for g in common.load("copies_" + kind.replace(", ", "_").replace(" ", "_") + ".pkl") if "pull_spread" in g[3]]
        lowest = {n: min(g[3]["pull_spread"] for g in got if g[2] == n) for n in {g[2] for g in got}}
        put(short + "Below", sum(real["pull"][n]["pull_spread"] < v for n, v in lowest.items()), "{}")             # flights in which every copy has a larger spread
        put(short + "AllBelow", 100 * np.mean([g[3]["pull_spread"] > real["pull"][g[2]]["pull_spread"] for g in got]), "{:.0f}")
        times = [f.strict[kind][0] for f in flights]
        put(short + "Response", np.median(times), "{:.1f}")
        put(short + "ResponseMin", min(times), "{:.2f}")
        put(short + "ResponseMax", max(times), "{:.1f}")


# ---- how strong could one leader be? And does the leader change during the flight?
def limits():
    if os.path.exists(common.path("limit.json")):
        g = common.read("limit.json")
        for v, short in (("alike", "LimitAlike"), ("uneven", "LimitUneven")):
            for q, w in ((0.0, "None"), (0.3, "Third"), (0.5, "Half"), (0.7, "Seventy"), (0.9, "Ninety")):
                x = [y for y in g if y["version"] == v and y["q"] == q]
                put(short + w, np.mean([y["spread"] for y in x]))
        put("LimitStudies", len({y["seed"] for y in g}), "{}")
    if os.path.exists(common.path("quiet.json")):
        g = common.read("quiet.json")
        for what, short in (("real", "Real"), ("equals", "Equal"), ("equals, varied", "Varied"), ("hierarchy", "Strict")):
            if "pieces spread" in g.get(what, {}):
                put("Piece" + short, np.nanmean(np.array(g[what]["pieces spread"], float)))
                put("PieceTop" + short, 100 * np.nanmean(np.array(g[what]["pieces top"], float)), "{:.0f}")
                put("Top" + short, 100 * np.nanmean(np.array(g[what]["all top"], float)), "{:.0f}")


faster()
halves()
strict()
limits()

# ---- checks
if os.path.exists(common.path("checks.json")):
    g = common.read("checks.json")
    put("CheckStudies", len(g["least"]["equals"]["0.5"]), "{}")
    for w, short in (("real", "Real"), ("equals", "Equal"), ("equals, fast", "Fast"), ("hierarchy", "Strict")):
        for lab, pl in (("homing, 2008", "Home"), ("circling, 2008", "Circle"), ("circling, newer", "New")):
            if w in g["rule"]:
                put("Rule" + pl + short, g["rule"][w][lab]["slope"], "{:.1f}")            # delay as a multiple of distance / speed
    share = {c: mean(g["least"]["real"][c], "directed") for c in ("0.5", "0.9")}
    put("LooseArrows", 100 * (1 - share["0.9"] / share["0.5"]), "{:.0f}")                 # arrows of real flights that a limit of 0.9 removes
    put("LoosePlace", mean(g["least"]["real"]["0.9"], "lead_front"))
    for w, short in (("real", "Real"), ("equals", "Equal"), ("equals, prompt", "Prompt")):
        v = np.array([x[0] for s, x in g["pull"][w].items() if not s.startswith("group")])
        put("Set" + short, f"{v.min():.2f} to {v.max():.2f}")
    put("Settings", len(v), "{}")
    if "hierarchy" in g["pull"]:
        w3 = {w: np.array([g["pull"][w][s] for s in sorted(g["pull"][w]) if not s.startswith("group")]) for w in ("real", "equals", "hierarchy")}
        for w, short in (("real", "Real"), ("equals", "Equal"), ("hierarchy", "Strict")):
            put("SpreadSet" + short, f"{w3[w][:, 3].min():.2f} to {w3[w][:, 3].max():.2f}")                         # medians over flights
            put("TopSet" + short, f"{100 * w3[w][:, 4].min():.0f} to {100 * w3[w][:, 4].max():.0f}")
            put("MeanPull" + short, g["pull"][w]["0.4|3|1.2"][5])
        put("SpreadSetTimes", (w3["hierarchy"][:, 3] / w3["real"][:, 3]).min(), "{:.1f}")  # at least this many times larger in the hierarchies
        bad = {s: g["pull"]["real"][s][6] for s in g["pull"]["real"] if not s.startswith("group")}
        put("UnstableMost", max(bad.values()), "{}")
        put("UnstableSlow", max(n for s, n in bad.items() if not s.startswith("0.2")), "{}")
    for w, short in (("all", "PrivateAll"), ("one", "PrivateOne")):
        x = [v for v in g["private"] if v["who"] == w]
        put(short + "Need", np.median([v["spread"][1] for v in x]))
        put(short + "Real", np.median([v["spread"][0] for v in x]))
        put(short + "Ratio", np.median([v["spread"][1] / v["spread"][0] for v in x]), "{:.1f}")
        put(short + "Least", min(v["spread"][1] / v["spread"][0] for v in x), "{:.1f}")
        put(short + "Gap", np.nanmedian(clean([v["gap"] for v in x])))

PUBLISHED = {"ff1": (17, 0), "ff2": (27, 0), "ff3": (10, 0), "ff4": (10, 1), "ff5": (37, 0), "ff6": (9, 0), "ff7": (5, 0), "ff8": (6, 0), "ff9": (20, 0),
             "ff10": (17, 0), "ff11": (31, 5), "hf1": (34, 7), "hf2": (29, 0), "hf3": (16, 0), "hf4": (28, 0)}        # arrows, loops: Suppl. Table 1 of 2010
TITLES = {"same": "All birds identical", "equals": "Equals: reaction times differ", "equals, varied": "Equals: all but influence differs",
          "equals, prompt": "Equals: cue reaches all at once", "equals, fast": "Equals: quick birds also fly faster", "speeds": "Equals: only preferred speeds differ", "front": "Front birds are watched more",
          "leader": "One leader, equal reaction times", "slow leader": "One leader, reacts 0.5 s later",
          "hierarchy": "One bird decides: hierarchy", "hierarchy, cue": "\\quad ... others also see the cue", "tree": "One bird decides: tree", "two levels": "One bird decides: two levels"}


def table(caption, label, columns, head, body, note="", size="\\small"):
    return "\n".join(["\\begin{table}[!htb]", "\\centering" + size, "\\caption{" + caption + "}", "\\label{" + label + "}", "\\setlength{\\tabcolsep}{4.5pt}",
                      "\\begin{tabular}{@{}" + columns + "@{}}", "\\toprule", head + "\\\\", "\\midrule"] + [r + "\\\\" for r in body]
                     + ["\\bottomrule", "\\end{tabular}", ("\\par\\vspace{3pt}\\parbox{0.95\\textwidth}{\\footnotesize " + note + "}" if note else ""), "\\end{table}", ""])


def num(x, form="{:.2f}"):
    return "--" if x is None or not np.isfinite(x) else re.sub(r"^-", lambda m: "$-$", form.format(x))


def tables(pre=False):
    """The tables of the appendix. pre: with the flocks of two levels, which only the version for Physical Review E describes."""
    out = []
    fl = real["flights"]
    body = []
    for name in ["ff" + str(i) for i in range(1, 12)] + ["hf" + str(i) for i in range(1, 5)]:
        v, x = fl[name], next(q for q in k if q["name"] == name)
        body.append(" & ".join([name.upper(), str(PUBLISHED[name][0]), str(v["links"]), str(PUBLISHED[name][1]), str(v["loops"]), num(v["share"]), num(v["lead_front"]),
                                num(x["r_lead"], "{:.3f}"), num(100 * x["same_way"], "{:.0f}") + "\\%"]))
    out.append("\\subsection*{The networks of 2010}\nTable~\\ref{tab:flights} compares our networks with the published ones. We find more arrows in 13 of the 15 flights, "
               "clearly more in FF4, FF7, FF9 and HF3. The main difference is probably which readings were left out. Loops appear in four flights here and in three in the "
               "published table; two of these are the same.\n")
    out.append(table("\\textbf{Flight by flight, 2008 set.} Arrows and directed loops for $C_{\\min}=0.5$: published (Supplementary Table 1 of \\citep{nagy2010}) and ours. "
                     "Then: share of the delays explained by one ranking, correlation of lead with place in front, and the match with a tuned flock of equals (correlation of leads; arrows that point the same way).",
                     "tab:flights", "lcccccccc", " & \\multicolumn{2}{c}{Arrows} & \\multicolumn{2}{c}{Loops} & One & Lead and & \\multicolumn{2}{c}{Tuned flock of equals}\\\\\nFlight & 2010 & ours & 2010 & ours & ranking & place, $r$ & leads, $r$ & arrows", body))
    body = []
    for kind in ("equals", "equals, varied", "equals, prompt", "equals, fast", "speeds", "same", "front", "leader", "slow leader", "hierarchy", "hierarchy, cue", "tree") + (("two levels",) if pre else ()):
        if kind in c:
            v = c[kind]
            place = num(mean(v, "place_lead"), "{:.1f}") if "leader" in kind or kind in ("hierarchy", "hierarchy, cue", "tree", "two levels") else "--"
            body.append(" & ".join([TITLES[kind]] + [num(mean(v, key), "{:.1f}" if key == "loop_flights" else "{:.2f}") for key in
                                                     ("directed", "delay", "loop_flights", "share", "lead_front", "pull_lead", "pull_front", "pull_spread")] + [place]))
    o = real["old"]
    body.insert(0, " & ".join(["\\emph{Real flights}", num(o["directed"]), num(o["delay"]), num(o["loop_flights"], "{:.0f}"), num(o["share"]), num(o["lead_front"]), OUT["PullLead"], OUT["PullFront"], OUT["PullSpread"], "--"]))
    out.append("\\subsection*{All kinds of copies}\nTable~\\ref{tab:kinds} lists every kind of copy that we tried. Differences in preferred speed alone, with turns tied to places on the "
               "route so that a bird in front reaches them first, gave too few arrows, even with differences as large as 1.5~m\\,s$^{-1}$ (standard deviation). In our model birds that react equally fast also turn "
               "almost at the same moment, wherever they fly.\n")
    out.append(table("\\textbf{All kinds of copies.} First five columns: the 15 flights of 2008. Pull: the \\nPullFlights{} flights of both sets with enough data. Last column: mean place of the true leader in the delay ranking (1 is first, the flocks have \\nSlowBirds{} birds on average). Means of \\nEqualStudies{} repeated studies (first kind of equals), \\nFastStudies{} (quick birds also fly faster), \\nSpeedsStudies{} (only preferred speeds), \\nTreeStudies{} (last " + ("three" if pre else "two") + " rows) and \\nVariedStudies{} (all others).",
                     "tab:kinds", "lccccccccc", " & Pairs with & Mean & Flights & One & Lead and & Pull and & Pull and & Spread & Place of\\\\\n & an arrow & delay (s) & with loops & ranking & place, $r$ & lead, $r$ & place, $r$ & of pull & leader", body, size="\\footnotesize"))
    body = []
    n = real["newer"]
    shown = ("equals", "equals, varied", "hierarchy", "leader", "slow leader")
    for lab, key, form in (("Pairs with an arrow", "directed", "{:.2f}"), ("Mean delay (s)", "delay", "{:.2f}"), ("Flights with loops (of 15)", "loop_flights", "{:.1f}"), ("Delays explained by one ranking", "share", "{:.2f}"), ("Lead with place in front, $r$", "lead_front", "{:.2f}")):
        body.append(" & ".join([lab, num(n[key], form if key != "loop_flights" else "{:.0f}")] + [num(mean(c.get(kind), "new_" + key), form) for kind in shown]))
    body.append(" & ".join(["Leads in two flights of one flock, $r$", OUT["RealBetweenNew"]] + [num(mean(c.get(kind), "between_new")) for kind in shown]))
    out.append(table("\\textbf{The same comparison for the 15 newer circling flights} \\citep{nagy2013}.", "tab:newer", "lcccccc", " & Real & Equals: & Equals: all but & One bird & Leader & Slow leader\\\\\n & flights & reaction times & influence differs & decides & & ", body))
    body = []
    for near in (25, 50, 100):
        for g, lab in (("circling flights, 2008", "circling 2008"), ("circling flights, newer", "circling newer"), ("homing flights, 2008", "homing 2008")):
            row = [f"{near}~m" if lab == "circling 2008" else "", lab]
            for test in ("distance / speed", "full geometry", "heading lead", "same pair, minute by minute"):
                x = next(t for t in d if t["near"] == near and t["group"] == g and t["test"] == test)
                row += [num(x["r"]), num(x["slope"])]
            body.append(" & ".join(row))
    out.append("\\subsection*{The distance rule}\nTable~\\ref{tab:distance} repeats the test of Eq.~\\eqref{eq:distance} with other limits for the distance between two birds. It also shows two longer formulas. "
               "``Full geometry'' uses distances weighted by the squared turning rate and adds the sideways term; ``heading lead'' uses the measured differences in direction, the first term of Eq.~\\eqref{eq:tstar}. "
               "In theory they are more exact. In practice they depend on turning rates of single birds, which are noisy. Only for the 2008 circling flights and pairs closer than 25~m is one of them better than plain distance, and for homing flights they fail.\n")
    out.append(table("\\textbf{Delay against prediction, with nothing fitted.} Correlation $r$ and slope through zero.", "tab:distance", "llcccccccc",
                     "Pairs & & \\multicolumn{2}{c}{distance / speed} & \\multicolumn{2}{c}{full geometry} & \\multicolumn{2}{c}{heading lead} & \\multicolumn{2}{c}{same pair, by minute}\\\\\ncloser than & flights & $r$ & slope & $r$ & slope & $r$ & slope & $r$ & slope", body))
    if os.path.exists(common.path("checks.json")):
        g = common.read("checks.json")
        body = []
        for lim in ("0.3", "0.5", "0.7", "0.9", "0.95"):
            row = [lim]
            for w in ("real", "equals", "equals, varied"):
                v = g["least"][w][lim]
                row += [num(mean(v, "directed")), num(mean(v, "loop_flights"), "{:.1f}"), num(mean(v, "lead_front"))]
            body.append(" & ".join(row))
        out.append("\\subsection*{Settings}\nTable~\\ref{tab:least} shows other limits for the lowest correlation at which a pair gets an arrow. In the copies nearly all pairs match better than 0.95, so the limit does not matter. Real pairs match less closely. A limit of 0.9 removes \\nLooseArrows\\% of the real arrows and most of the loops, and the link between lead and place becomes weaker ($r=\\nLoosePlace$). Real birds probably fly their own way now and then, which our copies never do.\\par\n"
                   "For pull we tried \\nSettings{} combinations of time step (0.2, 0.4, 0.6~s), number of lags (2, 3, 4) and horizon (0.8 to 2.4~s). Its correlation with the lead was \\nSetReal{} in real flights, "
                   "\\nSetEqual{} in flocks of equals and \\nSetPrompt{} in flocks of equals that get the cue at one moment. The settings used in the text were fixed before. In all \\nSettings{} cases the real value lies between those of the two kinds of copies. \\par\n"
                   "The spread of pull is divided by the mean pull, and this fails when the mean is close to zero. With the shortest time step the fitted equations are unstable in one or two real flights, and their pull means nothing. (With the longer steps, and so with the settings of the main text, no flight has this problem.) We therefore compare medians over flights here. The median spread was \\nSpreadSetReal{} in real flights, \\nSpreadSetEqual{} in flocks of equals and \\nSpreadSetStrict{} in strict hierarchies, and with the same settings it was always at least \\nSpreadSetTimes{} times as large in the hierarchies as in the real flights. "
                   "The strongest bird held \\nTopSetReal\\% of all pull in real flights and \\nTopSetStrict\\% in strict hierarchies. The mean pull itself is similar in real flights (\\nMeanPullReal), flocks of equals (\\nMeanPullEqual) and strict hierarchies (\\nMeanPullStrict; medians, settings of the main text), so the spreads can be compared.\n")
        out.append(table("\\textbf{Other thresholds.} 2008 set. $C_{\\min}$: lowest correlation at which a pair gets an arrow. Copies: means of \\nCheckStudies{} repeated studies.", "tab:least", "lccccccccc",
                         " & \\multicolumn{3}{c}{Real flights} & \\multicolumn{3}{c}{Equals: reaction times} & \\multicolumn{3}{c}{Equals: all but influence}\\\\\n$C_{\\min}$ & arrows & loops & place & arrows & loops & place & arrows & loops & place", body,
                         note="Arrows: share of pairs with an arrow. Loops: flights with loops, of 15. Place: correlation of lead with place in front."))
        body = []
        for lab in ("circling, 2008", "circling, newer", "homing, 2008"):
            for w, nm in (("real", "real"), ("equals", "equals"), ("equals, fast", "equals, quick birds also fly faster"), ("hierarchy", "one bird decides: hierarchy")):
                if w not in g["typical"]:
                    continue
                t0, r0 = g["typical"][w][lab], g["rule"][w][lab]
                body.append(" & ".join([lab if w == "real" else "", nm, num(t0["speed"], "{:.1f}"), num(t0["turning"]), num(t0["heading"], "{:.3f}"), num(t0["distance"], "{:.1f}"), num(t0["length"], "{:.1f}"), num(t0["width"], "{:.1f}"), num(r0["r"]), num(r0["slope"])]))
        out.append("\\subsection*{Are the copies like real flocks?}\nTable~\\ref{tab:typical} compares plain facts about real flights and copies. Speed, turning and alignment agree, because the copies are built to match them. "
                   "Distances between birds were not tuned. The plain copies are more compact than real flocks. This matters most in homing flights: while they fly straight, their birds keep hardly any order from front to back, so their delays are much longer than the mean distances predict. We therefore added copies in which quick birds also like to fly a little faster, just enough to keep each bird ahead by its lead times the speed. Their homing flocks are almost as long as real ones and follow Eq.~(\\ref{eq:distance}), and the evidence of the 2010 study stays the same (Table~\\ref{tab:kinds}). No copy shows the short delays of the real homing flights, which are only about half of what the distances predict (\\nRuleHomeReal). The strict hierarchies come closest (\\nRuleHomeStrict), but in them we set the distances by hand: every bird flies behind those it follows.\n")
        out.append(table("\\textbf{Real flights and their copies.} Speed (m\\,s$^{-1}$), standard deviation of the flock's turning rate (rad\\,s$^{-1}$), spread of directions (rad; two thirds of the birds are closer to the flock's direction), "
                         "median distance between two birds, length and width of the flock (m, root mean square), and the distance rule (correlation and slope of delay against distance ahead over speed; pairs up to 100~m).",
                         "tab:typical", "llcccccccc", "Flights & & speed & turning & directions & distance & length & width & $r$ & slope", body, size="\\footnotesize"))
    return "\n".join(out)


def claims():
    """Sentences of the paper that are written in words. Each must be true for the numbers in results/."""
    fl = real["flights"]
    old = [n for n in fl if n[2].isdigit()]
    yes = {"no loop in flocks with equal attention": OUT["LoopEqual"] == "0",
           "copies have fewer loops than real flights": float(OUT["EqualLoopFlights"]) < real["old"]["loop_flights"],
           "more arrows than published in 13 of 15 flights": sum(fl[n]["links"] > PUBLISHED[n][0] for n in old) == 13,
           "loops in four flights here, three published, two the same": [sum(fl[n]["loops"] > 0 for n in old), sum(v[1] > 0 for v in PUBLISHED.values()),
                                                                          sum(fl[n]["loops"] > 0 and PUBLISHED[n][1] > 0 for n in old)] == [4, 3, 2],
           "one dot outside the frame of Fig. 1b": OUT["DotsOut"] == "1"}
    if "PushFalse" in OUT:
        yes["delays never rank the slow leader first (8 minutes or longer)"] = all(OUT["PushSlow" + p + m + "Delay"] == "0" for p in ("Home", "Circle") for m in ("Five", "Ten", "Twenty", "Forty", "Eighty"))
    if "SetReal" in OUT:
        p = common.read("checks.json")["pull"]
        yes["real pull lies between the two kinds of copies for all settings"] = all(p["equals, prompt"][k][0] < v[0] < p["equals"][k][0] for k, v in p["real"].items() if not k.startswith("group"))
    if os.path.exists(common.path("quiet.json")):
        g = common.read("quiet.json")
        drop = {k: np.nanmean(np.array(v["busy lead"], float) - np.array(v["quiet lead"], float), axis=1) for k, v in g.items()}
        yes["pull and lead: the link gets weaker in quiet halves of flocks of equals"] = min(drop["equals"].min(), drop["equals, varied"].min()) > 0
        yes["pull and lead: the link does not get weaker in flocks with a leader"] = abs(drop["leader"].mean()) < 0.05
        yes["pull and lead: the real drop is in the range of flocks of equals, not of flocks with a leader"] = (
            drop["leader"].max() < drop["real"][0] and drop["equals, varied"].min() < drop["real"][0] < drop["equals"].max())
    if "StrictPullSpread" in OUT:
        yes["one bird decides: the real spread of pull is below every copy, in all flights"] = all(OUT[k + "Below"] == OUT["PullFlights"] for k in ("Strict", "Tree", "Star") if k + "Below" in OUT)
        for kind in [k for k in ("hierarchy", "hierarchy, cue", "tree", "two levels") if k in c]:
            m = {k: float(np.nanmean([r[k] for r in c[kind]])) for k in ("directed", "loop_flights", "passed", "share", "lead_front", "new_directed")}
            yes[kind + ": the evidence of 2010 again"] = 0.6 < m["directed"] and m["loop_flights"] < 0.5 and m["passed"] > 0.9 and m["share"] > 0.95 and m["lead_front"] > 0.8 and m["new_directed"] > 0.7
    if "SpreadSetTimes" in OUT:
        yes["pull is spread more evenly in real flights than in strict hierarchies, for all settings"] = float(OUT["SpreadSetTimes"]) > 1.5
        yes["pull is unstable in at most two real flights, and only with the shortest time step"] = OUT["UnstableMost"] == "2" and OUT["UnstableSlow"] == "0"
    if "LimitAlikeHalf" in OUT:
        top = float(OUT["PullSpread"]) + 1.96 * float(OUT["PullSpreadSE"])
        yes["one leader: half of the attention fits if birds are alike otherwise, 70% does not"] = float(OUT["LimitAlikeHalf"]) < top < float(OUT["LimitAlikeSeventy"])
        yes["one leader: birds that differ in other ways: nobody leads fits, half of the attention does not"] = float(OUT["LimitUnevenNone"]) < top < float(OUT["LimitUnevenHalf"])
    if "FastDirected" in OUT or "RuleHomeFast" in OUT:
        f = common.read("copies.json").get("equals, fast")
        if f:
            m = {k: float(np.nanmean([r[k] for r in f])) for k in ("directed", "loop_flights", "passed", "share", "lead_front")}
            yes["equals, quick birds also fly faster: same evidence as the other flocks of equals"] = (
                abs(m["directed"] - 0.70) < 0.06 and m["loop_flights"] < 0.5 and m["passed"] > 0.9 and m["share"] > 0.95 and m["lead_front"] > 0.9)
    for text, true in yes.items():
        if not true:
            print("NOT TRUE ANY MORE:", text)
    return len(yes)


if __name__ == "__main__":
    os.makedirs(PAPER, exist_ok=True)
    print(claims(), "sentences checked")
    main = os.path.join(PAPER, "main.tex")
    text = open(main, encoding="utf-8").read() if os.path.exists(main) else ""        # works without the text of the paper, too
    extra = tables()
    missing = sorted({m for m in re.findall(r"\\n([A-Z][A-Za-z]+)", text + extra) if m not in OUT})
    if missing:
        print("NOT YET KNOWN:", " ".join(missing))
    with open(os.path.join(PAPER, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% written by code/paper_numbers.py from results/ -- do not edit by hand\n")
        for name, text in OUT.items():
            f.write("\\newcommand{\\n" + name + "}{" + text + "}\n")
        for name in missing:
            f.write("\\newcommand{\\n" + name + "}{\\textbf{??}}\n")
    with open(os.path.join(PAPER, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("% written by code/paper_numbers.py from results/ -- do not edit by hand\n" + extra)
    print(len(OUT), "numbers")
    for name, text in OUT.items():
        print(f"{name:28s}{text}")
