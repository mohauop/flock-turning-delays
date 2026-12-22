"""Step 9. The 2010 paper reports that the birds' leads in circling and in homing flights agree (r = 0.797, 8 birds).

We could not repeat this. This script tries twelve ways of averaging and keeps them all: pairs closer than 100 or 10 m,
delays on the time grid or refined between grid points, lowest correlation 0.5, 0.9 or 0.99 (the paper's Fig. 3 uses 0.99).
It also compares our leads over all flights with the published ones.     python run_orders.py <pigeons.npz>"""
import sys

import common
import numpy as np
import delays
import pigeons

FREE, HOME = [f"ff{i}" for i in range(1, 12)], [f"hf{i}" for i in range(1, 5)]
PUBLISHED = dict(A=0.14, B=0.07, D=0.07, J=0.05, H=0.0, C=-0.05, I=-0.06, L=-0.19, G=-0.20)       # s, their Fig. 3a


def one(job):
    name, file, near = job
    f = pigeons.load(file)[name]
    a = delays.analyse(f, 5.0, near)
    return name, near, f["ids"], a["fine"], a["grid"], a["top"]


def agree(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return dict(r=np.corrcoef(a[m], b[m])[0, 1], birds=int(m.sum()))


if __name__ == "__main__":
    common.low_priority()
    got = common.run(one, [(k, sys.argv[1], near) for near in (100.0, 10.0) for k in FREE + HOME], note="orders")
    birds = sorted({b for g in got for b in g[2]})
    out = []
    for near in (100.0, 10.0):
        for what, column in (("refined", 3), ("time grid", 4)):
            for least in (0.5, 0.9, 0.99):
                tables = {}
                for g in got:
                    if g[1] == near:
                        at = np.ix_([birds.index(b) for b in g[2]], [birds.index(b) for b in g[2]])
                        tables[g[0]] = np.full((len(birds),) * 2, np.nan)
                        tables[g[0]][at] = np.where(np.nan_to_num(g[5]) > least, g[column], np.nan)

                def lead(flights):                       # mean of each pair over flights (two or more), then over partners
                    t = np.stack([tables[k] for k in flights])
                    mean = np.where(np.isfinite(t).sum(0) >= 2, np.nanmean(t, 0), np.nan)
                    np.fill_diagonal(mean, np.nan)
                    return np.nanmean(mean, 1)

                row = dict(near=near, delays=what, least=least, free_home=agree(lead(FREE), lead(HOME)),
                           published=agree(lead(FREE + HOME), np.array([PUBLISHED.get(b, np.nan) for b in birds])))
                out.append(row)
                print(f"closer than {near:3.0f} m, {what:9s}, correlation > {least}: circling and homing r {row['free_home']['r']:+.2f} ({row['free_home']['birds']} birds),"
                      f" all flights and the published leads r {row['published']['r']:+.2f} ({row['published']['birds']})")
    common.write("orders.json", out)
