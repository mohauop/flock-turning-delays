"""Step 6. For every real flight: a flock of equals (same influence for all) that shows the same ranking.

Only the reaction times are tuned. The tuned flock is then flown 10 times with fresh random numbers."""
import common
import numpy as np
import delays
import study

FLIGHTS = None


def leads(fl, tau, seed):
    f = study.copy(fl, "equals", seed, tau=tau)
    a = delays.analyse(f, 2.0)
    return delays.ranking(a["fine"], np.nan_to_num(a["top"]) > 0.5)[0], a


def one(k):
    fl, real = [x[k] if isinstance(x, list) else x[common.load("flights.pkl")[0][k].name] for x in common.load("flights.pkl")]
    goal = np.nan_to_num(fl.lead)
    tau = study.QUICK + (goal.max() - goal) / 0.8
    for turn in range(8):
        got = np.nanmean([leads(fl, tau, 5000 + 10 * turn + s)[0] for s in range(4)], 0)
        tau = tau + 0.8 * (np.nan_to_num(got) - goal)
        tau = tau - tau.min() + study.QUICK
    up = np.triu_indices(len(goal), 1)
    fresh = [leads(fl, tau, 9000 + s) for s in range(10)]
    use = np.isfinite(fl.lead)
    mean = np.nanmean([f[0] for f in fresh], 0)
    pair = np.nanmean([f[1]["fine"][up] for f in fresh], 0)
    arrow = (np.nan_to_num(real["top"][up]) > 0.5) & (real["grid"][up] != 0) & np.isfinite(pair)
    return dict(name=fl.name, ids=fl.ids, tau=tau, real=fl.lead, copy=mean, single=[f[0] for f in fresh],
                r_lead=study.corr(fl.lead, mean), r_single=float(np.mean([study.corr(fl.lead, f[0]) for f in fresh])),
                order=study.corr(np.argsort(np.argsort(fl.lead[use])).astype(float), np.argsort(np.argsort(mean[use])).astype(float)),
                r_pair=study.corr(real["fine"][up], pair), share=real["share"],
                same_way=float(np.mean(np.sign(real["fine"][up][arrow]) == np.sign(pair[arrow]))), arrows=int(arrow.sum()),
                pairs=np.column_stack([real["fine"][up], pair]),
                network=dict(real_grid=real["grid"], real_top=real["top"], copy_grid=fresh[0][1]["grid"], copy_top=fresh[0][1]["top"],
                             copy_lead=fresh[0][0]))


if __name__ == "__main__":
    common.low_priority()
    n = len(common.load("flights.pkl")[0])
    got = common.run(one, list(range(n)), note="ranks")
    common.write("ranks.json", got)
    for g in got:
        print(f"{g['name']:5s} leads: r {g['r_lead']:.3f} (one flight {g['r_single']:.3f}), order {g['order']:.3f} | pairs r {g['r_pair']:.3f}, one ranking explains {g['share']:.2f}"
              f" | arrows pointing the same way {g['same_way']:.2f} of {g['arrows']} | reaction times {min(g['tau']):.2f}-{max(g['tau']):.2f} s, median {np.median(g['tau']):.2f}")
    print("mean r of leads", np.mean([g["r_lead"] for g in got]), " arrows the same way", np.average([g["same_way"] for g in got], weights=[g["arrows"] for g in got]))
