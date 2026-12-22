"""Check your own tracks: would a group without leaders show the same delays?

    python check_tracks.py tracks.csv --smooth 0.4 --error 0.07

The file has a header line and the columns  time (s), animal, x (m), y (m).  One row per animal and moment, regular time
steps, missing rows are fine. For 3 to 14 animals.

  1. The tracks are analysed with the directional correlation delay method (Nagy et al. 2010).
  2. Copies are flown: groups of equals along the same turns. All animals have the same influence, only their reaction
     times differ. How strongly they differ is tuned so that the leads are as far apart as in your tracks.
  3. Both are printed side by side.

If the copies look like your tracks, the delays are no evidence for leaders. If they do not, look closer, but remember that
the copies follow one simple model that was made for pigeons: --rate is how fast an animal turns towards the others (1/s).
Animals that are much slower than pigeons are handled by scaling all lengths; delays do not depend on that."""
import argparse
import csv

import common
import numpy as np
import delays
import study
import turning

PIGEON = 16.0                                                         # m/s


def read(file):
    with open(file, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in list(csv.reader(f))[1:] if r]
    t = np.array([float(r[0]) for r in rows])
    who = np.array([r[1].strip() for r in rows])
    xy = np.array([[float(r[2]), float(r[3])] for r in rows])
    ids, times = sorted(set(who)), np.unique(np.round(t, 6))
    dt = float(np.round(np.median(np.diff(times)), 6))
    n = int(round((times[-1] - times[0]) / dt)) + 1
    p = np.full((2, len(ids), n), np.nan)
    p[:, [ids.index(w) for w in who], np.round((t - times[0]) / dt).astype(int)] = xy.T
    v = np.gradient(p, dt, axis=2)
    speed = np.hypot(*v)
    return dict(ids=ids, x=p[0], y=p[1], vx=v[0], vy=v[1], good=np.isfinite(speed) & (speed > 1e-6), dt=dt)


def numbers(f, group):
    r = study.look(f, group, None, False, tries=0)
    arrow = r["arrow"]
    return {"pairs with an arrow (share)": len(arrow) / max(r["pairs"], 1), "mean delay of the arrows (s)": arrow.mean() if len(arrow) else np.nan,
            "directed loops": r["loops"], "delays explained by one ranking (share)": r["share"], "lead with place in front (r)": r["lead_front"]}, r["lead"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--copies", type=int, default=20)
    p.add_argument("--smooth", type=float, default=0.4, help="how strongly your tracks were smoothed (s, width of a Gaussian); copies get the same")
    p.add_argument("--error", type=float, default=0.07, help="random error of one position in your raw data (m)")
    p.add_argument("--rate", type=float, default=2.5, help="how fast an animal turns towards the others (1/s)")
    p.add_argument("--near", type=float, default=100.0, help="animals further away than this from all others are left out (m)")
    a = p.parse_args()
    common.low_priority()
    f = read(a.file)
    n = len(f["ids"])
    if not 3 <= n <= 14:
        raise SystemExit(f"{n} animals: this script needs 3 to 14.")
    speed = float(np.nanmedian(np.hypot(f["vx"], f["vy"])[f["good"]]))
    scale = 1.0 if 8 < speed < 30 else PIGEON / speed
    for k in ("x", "y", "vx", "vy"):
        f[k] = f[k] * scale
    group = turning.main_group(f, a.near * scale)
    study.GPS, study.RATE = a.error * scale, a.rate
    real, lead = numbers(f, group)
    fl = study.Flight("my0", f, group)
    fl.smooth = a.smooth
    study.calibrate(fl, speeds=False)
    copies, taus = [], []
    for s in range(a.copies):
        c = study.copy(fl, "equals", 1000 + s)
        copies.append(numbers(c, fl.mask)[0])
        taus.append(c["tau"])
    print(f"{n} animals, {f['good'].any(0).sum() * f['dt'] / 60:.1f} minutes, one record every {f['dt']:g} s, median speed {speed:.2f} m/s" + (f", lengths scaled by {scale:.2f}" if scale != 1 else ""))
    print("leads (s), earliest first: " + ", ".join(f"{f['ids'][i]} {lead[i]:+.2f}" for i in np.argsort(-np.nan_to_num(lead, nan=-9)) if np.isfinite(lead[i])))
    print(f"\n{'':42s}{'your tracks':>12s}   groups of equals: mean [lowest to highest of {a.copies}]")
    for k, v in real.items():
        c = np.array([x[k] for x in copies], float)
        print(f"{k:42s}{v:12.2f}   {np.nanmean(c):.2f} [{np.nanmin(c):.2f} to {np.nanmax(c):.2f}]")
    gap = np.mean([np.ptp(c) for c in taus])
    print(f"\nTo get such leads, the reaction times of the equals had to differ by {gap:.1f} s on average. Is that possible for your animals?")
