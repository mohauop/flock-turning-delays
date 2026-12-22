"""Draw the figures of the paper from the files in results/.     python figures.py [number ...]

With --journal they are drawn in the style that the Royal Society journals ask for (Times, 9 pt, nothing below 7.5 pt,
parts marked (a), (b), ... , PNG with 600 dpi) and written to interface/figures/. With --pre they follow the rules of
Physical Review E (capital letters and symbols of a decent size, different symbols as well as colors, no transparency) and
are written to pre/figures/ as PNG (600 dpi) and EPS."""
import os
import re
import shutil
import subprocess
import sys

import common
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

JOURNAL, PRE = "--journal" in sys.argv, "--pre" in sys.argv
HOME = os.path.dirname(common.RESULTS)
FIGURES = os.path.join(HOME, "interface" if JOURNAL else "pre" if PRE else "", "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#a8a8a8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "savefig.dpi": 300})
if JOURNAL:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "normal",
                         "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "savefig.dpi": 600})


if PRE:
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.labelsize": 8.5, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
                         "legend.fontsize": 8.2, "ps.fonttype": 3, "savefig.dpi": 600})
ROUND, SQUARE, TRIANGLE = ("o", "s", "^") if PRE else ("o", "o", "o")     # symbols that tell the same as the colors
DASH, DOTS = ((0, (5, 2)), (0, (1.2, 1.4))) if PRE else ("-", "-")


def pt(size):
    """Size of small text: as given, one point larger in the first journal version (Times is a small font), 8.2 for Physical Review."""
    return size + 1 if JOURNAL else max(size, 8.2) if PRE else size


def pale(color, part):
    """A pale version of a color: transparent, or mixed with white where the file format knows no transparency."""
    if not PRE:
        return dict(color=color, alpha=part)
    c = np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)])
    return dict(color="#%02x%02x%02x" % tuple(np.round(255 - part * (255 - c)).astype(int)))


def sample(q, n=400):
    """A random sample of the points, where single points must be large enough to be seen."""
    return q[np.random.default_rng(1).permutation(len(q))[:n]]


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def one_to_one(ax, lo, hi, text=None):
    ax.plot([lo, hi], [lo, hi], color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=4)
    if text:
        ax.annotate(text, (hi, hi), (-2, -14), textcoords="offset points", ha="right", va="top", fontsize=pt(7), color=SOFT)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    if JOURNAL or PRE:
        for a in fig.axes:                                            # "a  Title" becomes "(a) Title" with a slanted letter
            part = re.fullmatch(r"([a-z])  (.*)", a.get_title(loc="left"))
            if part:
                a.title.set_text("")
                a._left_title.set_text(f"($\\mathit{{{part[1]}}}$) {part[2]}" if JOURNAL else f"({part[1]}) {part[2]}")
        name = ("figure" if JOURNAL else "fig") + re.search(r"fig(\d+)", name)[1]
    for kind in ("png",) if JOURNAL else ("png", "eps") if PRE else ("pdf", "png"):
        file = os.path.join(FIGURES, f"{name}.{kind}")
        if kind == "eps" and shutil.which("pdftops"):                 # EPS made from PDF keeps its text in all programs
            fig.savefig(file[:-3] + "pdf", bbox_inches="tight", pad_inches=0.04)
            subprocess.run(["pdftops", "-eps", "-level3", file[:-3] + "pdf", file], check=True)
            os.remove(file[:-3] + "pdf")
        else:
            fig.savefig(file, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def bird(ax, x, y, angle, color, size=1.0):
    p = np.array([[1.5, 0], [-0.7, 0.9], [-0.2, 0], [-0.7, -0.9]]) * size
    c, s = np.cos(angle), np.sin(angle)
    ax.add_patch(Polygon(p @ np.array([[c, s], [-s, c]]) + [x, y], closed=True, fc=color, ec="white", lw=1, zorder=5))


def figure1():
    """Delay = distance ahead / speed."""
    d = common.read("distance.json")
    dots = d["dots"]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(width_ratios=[1.0, 1.1, 1.1], wspace=0.46))
    a = ax[0]
    s = np.linspace(0, 1, 200)
    k = np.concatenate([np.zeros(70), np.linspace(0, 1, 40), np.ones(90)]) * 1.45
    x, y = np.cumsum(np.cos(k)), np.cumsum(np.sin(k))
    a.plot(x, y, color=GRID, lw=9, solid_capstyle="round", zorder=1)
    for i, col in ((150, BLUE), (62, ORANGE)):
        bird(a, x[i], y[i], k[i], col, 7)
    a.text(x[150] - 13, y[150] + 2, "A has turned", fontsize=pt(7.5), va="center", ha="right")
    a.text(x[62] - 6, y[62] + 17, "B turns $r/v$\nseconds later", fontsize=pt(7.5), va="bottom", ha="center")
    a.text(x[100] + 4, y[100] - 20, f"$r$ {'meters' if PRE else 'metres'} apart,\nspeed $v$", fontsize=pt(7.5), color=SOFT, va="top", ha="center")
    a.axis("off")
    a.set_xlim(-8, 128)
    a.set_ylim(-50, 105)
    a.set_title("a  Same path, same turn")
    a = ax[1]
    for lab, col, sym in (("circling flights, 2008", BLUE, ROUND), ("circling flights, newer", ORANGE, SQUARE), ("homing flights, 2008", AQUA, TRIANGLE)):
        q = np.array(dots[f"50|{lab}"]["pairs"])
        a.plot(q[:, 1], q[:, 0], sym, ms=3.4 if PRE else 3, color=col, mec="white", mew=0.3, alpha=1 if PRE else 0.85, label=lab, zorder=3)
    grid(a)
    one_to_one(a, -1.4, 1.4)
    a.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.9), xlabel="distance ahead / speed (s)", ylabel="measured delay (s)", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    a.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.02), handletextpad=0.1, labelspacing=0.25, borderpad=0.1)
    a.set_title("b  Pairs of birds, whole flights")
    a = ax[2]
    for lab, col, sym in (("circling flights, 2008", BLUE, ROUND), ("circling flights, newer", ORANGE, SQUARE)):
        q = np.array(dots[f"50|{lab}"]["inside"])
        if PRE:
            a.plot(*sample(q)[:, 1::-1].T, sym, ms=2.9, mec="white", mew=0.2, zorder=2, **pale(col, 0.45))
        else:
            a.plot(q[:, 1], q[:, 0], ".", ms=1.6, color=col, alpha=0.25, mec="none", zorder=2, rasterized=True)
    for lab, col, sym in (("circling flights, 2008", BLUE, ROUND), ("circling flights, newer", ORANGE, SQUARE)):
        q = np.array(dots[f"50|{lab}"]["inside"])
        edge = np.quantile(q[:, 1], np.linspace(0, 1, 11))
        b = np.clip(np.digitize(q[:, 1], edge) - 1, 0, 9)
        a.plot([q[b == k, 1].mean() for k in range(10)], [q[b == k, 0].mean() for k in range(10)], sym, ms=5.5, color=col, mec="white", mew=0.8,
               zorder=5, label=lab.replace("circling flights, ", "") + (", means" if PRE else ", mean of a tenth"))
    grid(a)
    one_to_one(a, -1.4, 1.4)
    a.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.9), xlabel="change in distance / speed (s)", ylabel="change in delay (s)", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    a.legend(loc="lower right" if PRE else "upper left", bbox_to_anchor=(1.04, -0.02) if PRE else (-0.03, 1.02), handletextpad=0.1, labelspacing=0.25, borderpad=0.1)
    a.set_title("c  Same pair, minute by minute")
    save(fig, "fig1_distance")


def network(a, grid_, top, lead, names, title, order):
    """Birds from the earliest (top) to the latest; an arrow points from the bird that turns first."""
    n = len(lead)
    place = {b: k for k, b in enumerate(order)}
    side = [0.0, 0.62, -0.62, 0.3, -0.3, 0.75, -0.75, 0.1, 0.5, -0.45]
    xy = {b: (side[place[b] % 10], -place[b]) for b in order}
    for i in range(n):
        for j in range(n):
            if top[i][j] is not None and top[i][j] > 0.5 and grid_[i][j] > 0 and i in xy and j in xy:
                up = place[i] > place[j]
                a.add_patch(FancyArrowPatch(xy[i], xy[j], arrowstyle="-|>", mutation_scale=6, lw=1.6 if up and PRE else 0.7, color=ORANGE if up else "#8fa3b8", alpha=1 if up or PRE else 0.75,
                                            shrinkA=6.5, shrinkB=6.5, zorder=3 if up else 2, connectionstyle="arc3,rad=0.08"))
    for b in order:
        a.plot(*xy[b], "o", ms=12, color=BLUE, mec="white", mew=1, zorder=4)
        a.text(*xy[b], names[b], ha="center", va="center", color="white", fontsize=pt(7.5), fontweight="bold", zorder=5)
    a.set(xlim=(-1.05, 1.05), ylim=(-n + 0.4, 0.6))
    a.axis("off")
    a.set_title(title)


def figure2():
    """The lag equation, and a leader that reacts slowly."""
    d = common.read("theory.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw=dict(width_ratios=[1.1, 1, 1], wspace=0.4))
    a = ax[0]
    for start, col, name, sym in (("alone", ORANGE, "each bird" if PRE else "each bird on its own", SQUARE), ("one bird", AQUA, "one bird" if PRE else "always one bird", TRIANGLE),
                                  ("together", BLUE, "shared cue" if PRE else "all birds, same cue", ROUND)):
        q = [x for x in d["formula"] if x["start"] == start]
        x, y = np.concatenate([k["theory"] for k in q]).astype(float), np.concatenate([np.array(k["measured"], float) for k in q])
        ok = np.isfinite(y) & (np.abs(x) < 4.8)
        if PRE:
            a.plot(*sample(np.column_stack([x[ok], y[ok]])).T, sym, ms=3, color=col, mec="white", mew=0.25, zorder=3)
        else:
            a.plot(x[ok], y[ok], ".", ms=2.2, color=col, alpha=0.5, mec="none", rasterized=True, zorder=3)
        a.plot([], [], sym, ms=4.5, color=col, label=name)
    grid(a)
    one_to_one(a, -4.5, 4.5)
    a.set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel="delay from the lag equation (s)", ylabel="delay in the simulation (s)", xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
    a.legend(loc="lower right" if PRE else "upper left", bbox_to_anchor=(1.04, -0.03) if PRE else (-0.05 if JOURNAL else -0.03, 1.03 if JOURNAL else 1.02), handletextpad=-0.1 if JOURNAL else 0.1, labelspacing=0.2 if JOURNAL else 0.25, borderpad=0.1,
             fontsize=7.8 if JOURNAL else None, title="Turns come from" if PRE else "Who starts turns", title_fontsize=8 if JOURNAL else pt(7.5), alignment="left")
    a.set_title("a  576 simulated flocks" if len(d["formula"]) == 576 else f"a  {len(d['formula'])} simulated flocks")
    for a, start, title in ((ax[1], "together", "b  Turns start from a shared cue"), (ax[2], "alone", "c  Each bird starts turns alone")):
        for w, col, name, sym, line in ((0.6, BLUE, "60%", ROUND, "-"), (0.3, ORANGE, "30%", SQUARE, DASH), (1 / 9, AQUA, "11% (equal)", TRIANGLE, DOTS)):
            q = [x for x in d["leader"] if x["start"] == start and abs(x["weight"] - w) < 1e-3]
            e = sorted({round(x["extra"], 3) for x in q})
            a.plot(e, [np.mean([x["theory"] for x in q if round(x["extra"], 3) == k]) for k in e], color=col, lw=1.6, ls=line, zorder=3)
            a.plot(e, [np.mean([x["measured"] for x in q if round(x["extra"], 3) == k]) for k in e], sym, ms=4.5, color=col, mec="white", mew=0.7, zorder=4, label=name)
        a.axhline(0, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=2)
        grid(a)
        a.set(xlabel="extra reaction time of bird 1 (s)", ylabel="lead of bird 1 (s)", xlim=(-0.05, 1.05), ylim=(-1.05, 0.95), yticks=[-1, -0.5, 0, 0.5])
        a.set_title(title)
    ax[1].legend(loc="upper right", bbox_to_anchor=(1.03, 1.02), handletextpad=0.1, labelspacing=0.25, borderpad=0.1, title="Attention that bird 1 gets", title_fontsize=pt(7.5), alignment="left")
    save(fig, "fig2_lags")


def figure3(name="hf4"):
    """A real ranking and a flock of equals with the same ranking."""
    r = common.read("ranks.json")
    g = next(x for x in r if x["name"] == name)
    q = g["network"]
    order = [int(i) for i in np.argsort([-(v if v is not None else -9) for v in g["real"]])]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.22))
    network(ax[0], q["real_grid"], q["real_top"], g["real"], g["ids"], "a  Real pigeons", order)
    network(ax[1], q["copy_grid"], q["copy_top"], q["copy_lead"], g["ids"], "b  Flock of equals", order)
    a = ax[2]
    x = np.concatenate([np.array(k["real"], float) for k in r])
    y = np.concatenate([np.array(k["single"][0], float) for k in r])
    a.plot(x, y, "o", ms=3.6, color=BLUE, mec="white", mew=0.4, zorder=3)
    grid(a)
    one_to_one(a, -1.4, 1.4)
    a.set(xlim=(-1.4, 1.1), ylim=(-1.4, 1.1), xlabel="lead of a bird, real flight (s)", ylabel="lead in a flock of equals (s)", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    a.set_aspect("equal", anchor="N")
    a.set_title("c  All 30 flights")
    save(fig, "fig3_equals")


def ranges(a, y, values, color, size=6.0, sym="o"):
    """Mean and the range that holds 95% of the values."""
    v = np.array([q for q in values if q is not None], float)
    v = v[np.isfinite(v)]
    a.plot(np.quantile(v, [0.025, 0.975]), [y, y], color=color, lw=1.8, solid_capstyle="round", zorder=3)
    a.plot(v.mean(), y, sym, ms=size, color=color, mec="white", mew=1, zorder=4)


NAMES = {"equals": "nobody leads: quick and slow", "equals, prompt": "  ... cue reaches all at once", "equals, varied": "  ... also other differences",
         "front": "front birds are watched more", "leader": "leader with half of the attention", "slow leader": "  ... who reacts slowly",
         "hierarchy": "one bird decides: hierarchy", "tree": "one bird decides: tree"}
if PRE:
    NAMES["two levels"] = "one bird decides: two levels"


def figure4():
    """A measure that finds known leaders, and what it says about real pigeons."""
    got, copies, real = common.read("leaders.json"), common.read("copies.json"), common.read("real.json")
    fig = plt.figure(figsize=(7.1, 5.5))
    a = fig.add_axes([0.17, 0.615, 0.31, 0.31])
    y, ticks = 0, []
    for late, group in ((False, "cue reaches all at once"), (True, "slow birds notice the cue late")):
        a.text(-0.97, y - 0.62, group, fontsize=pt(7.5), color=SOFT, va="center", zorder=5, bbox=dict(fc="white", ec="none", pad=0.8))
        for kind in ("quick leader", "slow leader", "unequal attention"):
            q = [x for x in got if x["kind"] == kind and x["late"] == late]
            ranges(a, y + 0.16, [x["by_lead"] for x in q], ORANGE, sym=SQUARE)
            ranges(a, y - 0.16, [x["by_pull"] for x in q], BLUE)
            ticks.append((y, kind))
            y += 1
        y += 0.9
    a.axvline(0, color=GREY, lw=0.8, zorder=1)
    grid(a, "x")
    a.set(xlim=(-1.02, 1.05), ylim=(y - 1.3, -1.05), xlabel="correlation with true influence", yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks], xticks=[-1, -0.5, 0, 0.5, 1])
    a.plot([], [], "o", ms=6, color=BLUE, label="pull")
    a.plot([], [], SQUARE, ms=6, color=ORANGE, label="delay rank")
    a.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, handletextpad=0.1, columnspacing=1.2, borderpad=0)
    a.set_title("a  Simulated flocks, truth known", pad=20)

    # b: one bird gets more and more of everybody's attention
    a = fig.add_axes([0.62, 0.615, 0.36, 0.31])
    spread = np.array([v["pull_spread"] for v in real["pull"].values()], float)
    se = spread.std(ddof=1) / len(spread) ** 0.5
    band = (spread.mean() - 1.96 * se, spread.mean() + 1.96 * se)
    a.axhspan(*band, lw=0, **pale(INK, 0.10))
    a.axhline(spread.mean(), color=INK, lw=1.4, zorder=2)
    limit = common.read("limit.json")
    shares = sorted({g["q"] for g in limit})
    for version, fill, name in (("uneven", BLUE, "birds also differ otherwise" if PRE else "birds also differ in other ways"), ("alike", "white", "birds alike otherwise" if PRE else "birds alike in all other ways")):
        m = np.array([[np.mean([g["spread"] for g in limit if g["version"] == version and g["q"] == q and g["seed"] == s]) for s in sorted({g["seed"] for g in limit})] for q in shares])
        a.fill_between(shares, m.min(1), m.max(1), lw=0, **pale(BLUE, 0.15))
        a.plot(shares, m.mean(1), "-o" if fill == BLUE else "--o", color=BLUE, lw=1.6, ms=5, mfc=fill, mec=BLUE, mew=1.1, label=name, zorder=3)
    for x, kind, name in ((1.14, "hierarchy", "hierarchy"), (1.35, "tree", "tree")):
        v = np.array([g["pull_spread"] for g in copies[kind]], float)
        a.plot([x, x], np.quantile(v, [0.025, 0.975]), color=BLUE, lw=1.8, solid_capstyle="round", zorder=3)
        a.plot(x, v.mean(), "o", ms=6, color=BLUE, mec="white", mew=1, zorder=4)
        a.annotate(name, (x, np.quantile(v, 0.025)), (0, -4), textcoords="offset points", ha="center", va="top", fontsize=pt(7), color=SOFT, bbox=dict(fc="white", ec="none", pad=0.6))
    a.axvline(0.98, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    a.annotate("real pigeons", (1.24, band[1]), (0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=pt(7), color=INK)
    grid(a, "y")
    a.set(xlim=(-0.05, 1.46), ylim=(0, 2.75), xlabel="share of everybody's attention that one bird gets", ylabel="spread of pull between birds", xticks=[0, 0.3, 0.5, 0.7, 0.9, 1.24], xticklabels=["0", "0.3", "0.5", "0.7", "0.9", "one bird\ndecides"])
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.5, borderpad=0, labelspacing=0.4, handlelength=1.5 if JOURNAL or PRE else None)
    a.set_title("b  How unequal are the birds?", pad=20)

    # c, d: the copies of the real flights
    kinds = [k for k in NAMES if k in copies]
    for box, key, title, label, lim, at in (([0.26, 0.07, 0.33, 0.35], "pull_lead", "c  Do early birds have more pull?", "correlation of pull with delay rank", (-1.02, 1.05), [-1, -0.5, 0, 0.5, 1]),
                                            ([0.65, 0.07, 0.33, 0.35], "pull_spread", "d  Is pull piled up on few birds?", "spread of pull between birds", (0, 2.75), [0, 0.5, 1, 1.5, 2, 2.5])):
        a = fig.add_axes(box)
        r = np.array([v[key] for v in real["pull"].values()], float)
        se = r.std(ddof=1) / len(r) ** 0.5
        a.axvspan(r.mean() - 1.96 * se, r.mean() + 1.96 * se, lw=0, **pale(INK, 0.10))
        a.axvline(r.mean(), color=INK, lw=1.4, zorder=2)
        for y, k in enumerate(kinds):
            ranges(a, y, [x[key] for x in copies[k]], BLUE)
        grid(a, "x")
        if lim[0] < 0:
            a.axvline(0, color=GREY, lw=0.8, zorder=1)
        first = key == "pull_lead"
        a.set(ylim=(len(kinds) - 0.45, -0.6), xlim=lim, xlabel=label, yticks=range(len(kinds)), yticklabels=[NAMES[k] for k in kinds] if first else [], xticks=at)
        if first:
            a.plot([], [], "-", lw=1.4, color=INK, label="real pigeons")
            a.plot([], [], "o", ms=6, color=BLUE, label="copies")
            a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.2, borderpad=0)
        a.set_title(title, pad=20)
    save(fig, "fig4_pull")


def figure5():
    """How many pushes it takes to find a slow leader."""
    got = common.read("push.json")
    fig, ax = plt.subplots(2, 1, figsize=(3.35, 4.7), gridspec_kw=dict(hspace=0.24), sharex=True) if PRE else plt.subplots(1, 2, figsize=(5.6, 2.45), gridspec_kw=dict(wspace=0.28), sharey=True)
    for a, place, title in ((ax[0], "homing", "a  Homing flights"), (ax[1], "circling", "b  Circling flights")):
        q = [x for x in got if x["kind"] == "slow leader" and x["place"] == place]
        for what, col, name, sym, line in (("push", AQUA, "push experiment", TRIANGLE, "-"), ("pull", BLUE, "pull, no pushes", ROUND, DASH), ("lead", ORANGE, "delay rank, no pushes", SQUARE, DOTS)):
            m = sorted(int(k) for k in q[0][what])
            y = [np.mean([np.nanargmax(np.array(v, float)) == 0 for x in q for v in x[what][str(k)]]) for k in m]
            a.plot(m, y, ls=line, lw=1.8, color=col, zorder=3)
            a.plot(m, y, sym, ms=5.5, color=col, mec="white", mew=0.9, zorder=4, label=name)
        a.axhline(0.1, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=2)
        a.set_xscale("log")
        a.set(xticks=[2, 5, 10, 20, 40, 80], xticklabels=["2", "5", "10", "20", "40", "80"], ylim=(-0.05 if PRE else -0.03, 1.04), xlabel="" if PRE and a is ax[0] else "pushes per bird")
        a.minorticks_off()
        grid(a)
        a.set_title(title)
    for a in ax if PRE else ax[:1]:
        a.set_ylabel("share of records in which\nthe leader comes out first")
    ax[1].text(80, 0.115, "guessing", fontsize=pt(7), color=SOFT, ha="right", va="bottom")
    ax[1].legend(loc="lower right", bbox_to_anchor=(1.02, 0.165 if JOURNAL else 0.19), handletextpad=0.1, labelspacing=0.3, borderpad=0.1)
    save(fig, "fig5_push")


if __name__ == "__main__":
    want = [k for k in sys.argv[1:] if not k.startswith("--")] or ["1", "2", "3", "4", "5"]
    for k in want:
        globals()["figure" + k]()
