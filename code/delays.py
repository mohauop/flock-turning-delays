"""The directional correlation delay method of Nagy et al. (Nature 464, 890, 2010), and tests of what it shows."""
import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=False)
def correlation(ux, uy, good, x, y, lags, near):
    """C_ij(lag) = average of u_i(t) . u_j(t + lag) over the times when both birds fly and are closer than `near` at t."""
    n, steps = ux.shape
    c = np.full((n, n, len(lags)), np.nan)
    count = np.zeros((n, n, len(lags)), np.int64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for q in range(len(lags)):
                k = lags[q]
                s, m = 0.0, 0
                for t in range(max(0, -k), min(steps, steps - k)):
                    if good[i, t] and good[j, t + k] and good[j, t]:
                        dx = x[i, t] - x[j, t]
                        dy = y[i, t] - y[j, t]
                        if dx * dx + dy * dy < near * near:
                            s += ux[i, t] * ux[j, t + k] + uy[i, t] * uy[j, t + k]
                            m += 1
                count[i, j, q] = m
                if m > 0:
                    c[i, j, q] = s / m
    return c, count


def best_lag(c, lags, dt):
    """The lag with the highest correlation, on the time grid (as in the paper) and refined between grid points."""
    n = len(c)
    grid = np.full((n, n), np.nan)
    fine = np.full((n, n), np.nan)
    top = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            both = 0.5 * (c[i, j] + c[j, i][::-1])            # the two directions differ only through missing readings
            if not np.isfinite(both).any():
                continue
            q = int(np.nanargmax(both))
            grid[i, j] = lags[q] * dt
            top[i, j] = top[j, i] = both[q]
            step = 0.0
            if 0 < q < len(lags) - 1:
                a, b, d = both[q - 1], both[q], both[q + 1]
                if a - 2 * b + d < 0:
                    step = 0.5 * (a - d) / (a - 2 * b + d)
            fine[i, j] = (lags[q] + step) * dt
            grid[j, i], fine[j, i] = -grid[i, j], -fine[i, j]
    return grid, fine, top


def links(delay, top, least):
    """Arrow i -> j when i leads j (positive delay) and the correlation passes the threshold."""
    return (np.nan_to_num(delay) > 1e-9) & (np.nan_to_num(top) > least)


@nb.njit(cache=True)
def loops(a):
    """All directed loops, of every length. Each is found once, from its lowest-numbered bird."""
    n = len(a)
    total = 0
    path = np.zeros(n + 1, np.int64)
    nxt = np.zeros(n + 1, np.int64)
    used = np.zeros(n, np.bool_)
    for start in range(n):
        used[:] = False
        depth = 0
        path[0] = start
        nxt[0] = start
        used[start] = True
        while depth >= 0:
            here = path[depth]
            k = nxt[depth]
            moved = False
            while k < n:
                if a[here, k]:
                    if k == start and depth >= 1:
                        total += 1
                    elif k > start and not used[k]:
                        nxt[depth] = k + 1
                        depth += 1
                        path[depth] = k
                        nxt[depth] = start
                        used[k] = True
                        moved = True
                        break
                k += 1
            if not moved:
                used[path[depth]] = False
                depth -= 1
    return total


@nb.njit(cache=True)
def triangles(a):
    """Directed loops of length three."""
    n = len(a)
    t = 0
    for i in range(n):
        for j in range(n):
            if a[i, j]:
                for k in range(n):
                    if a[j, k] and a[k, i]:
                        t += 1
    return t // 3


@nb.njit(cache=True)
def forward_share(a):
    """Q_hier: the largest share of arrows that point the same way in one ranking of the birds (exact)."""
    n = len(a)
    m = 0
    out = np.zeros(n, np.int64)
    for i in range(n):
        for j in range(n):
            if a[i, j]:
                m += 1
                out[i] |= 1 << j
    if m == 0:
        return 1.0
    best = np.zeros(1 << n, np.int64)
    for s in range(1, 1 << n):                       # best[s]: most forward arrows when the birds in s fill the top places
        b = -1
        for last in range(n):
            if s >> last & 1:
                rest = s & ~(1 << last)
                got = best[rest]
                for i in range(n):
                    if rest >> i & 1 and a[i, last]:
                        got += 1
                if got > b:
                    b = got
        best[s] = b
    return best[(1 << n) - 1] / m


@nb.njit(cache=True)
def chance_of_loops(nodes, arrows, seen, tries, seed):
    """The paper's test: how often do random arrows on the same birds give as few loops as were seen?"""
    np.random.seed(seed)
    pairs = nodes * (nodes - 1) // 2
    pi = np.zeros(pairs, np.int64)
    pj = np.zeros(pairs, np.int64)
    q = 0
    for i in range(nodes):
        for j in range(i + 1, nodes):
            pi[q], pj[q] = i, j
            q += 1
    hits = 0
    for _ in range(tries):
        order = np.random.permutation(pairs)
        a = np.zeros((nodes, nodes), np.bool_)
        for q in order[:arrows]:
            if np.random.random() < 0.5:
                a[pi[q], pj[q]] = True
            else:
                a[pj[q], pi[q]] = True
        if few_loops(a, seen):
            hits += 1
    return hits / tries


@nb.njit(cache=True)
def few_loops(a, most):
    """True if the network has at most `most` loops. Checks the cheap case first."""
    if most == 0:
        n = len(a)                                   # no loops at all: keep removing birds that nobody leads
        left = np.ones(n, np.bool_)
        for _ in range(n):
            gone = False
            for j in range(n):
                if left[j]:
                    led = False
                    for i in range(n):
                        if left[i] and a[i, j]:
                            led = True
                            break
                    if not led:
                        left[j] = False
                        gone = True
            if not gone:
                break
        return not left.any()
    if triangles(a) > most:
        return False
    return loops(a) <= most


def ranking(delay, use=None):
    """Fit every pair delay as (lead of i) - (lead of j). Returns the leads and the share of the delays explained."""
    n = len(delay)
    ok = np.isfinite(delay) if use is None else (np.isfinite(delay) & use)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if ok[i, j]:
                r = np.zeros(n)
                r[i], r[j] = 1, -1
                rows.append(r)
                rhs.append(delay[i, j])
    if not rows:
        return np.full(n, np.nan), np.nan
    m, d = np.array(rows), np.array(rhs)
    lead = np.linalg.lstsq(m, d, rcond=None)[0]
    alone = ~(np.abs(m).sum(0) > 0)
    lead[alone] = np.nan
    lead -= np.nanmean(lead)
    left = d - m @ np.nan_to_num(lead)
    total = (d ** 2).sum()
    return lead, 1 - (left ** 2).sum() / total if total > 0 else np.nan


def analyse(flight, longest=5.0, near=100.0):
    """Everything about one flight: correlations, delays, and the group sizes used."""
    speed = np.hypot(flight["vx"], flight["vy"])
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = flight["vx"] / speed, flight["vy"] / speed
    good = flight["good"] & np.isfinite(ux)
    ux, uy = np.nan_to_num(ux), np.nan_to_num(uy)
    x, y = np.nan_to_num(flight["x"], nan=1e9), np.nan_to_num(flight["y"], nan=1e9)
    k = int(round(longest / flight["dt"]))
    lags = np.arange(-k, k + 1)
    c, count = correlation(ux, uy, good, x, y, lags, near)
    grid, fine, top = best_lag(c, lags, flight["dt"])
    return dict(c=c, lags=lags * flight["dt"], grid=grid, fine=fine, top=top, overlap=count[:, :, k])


def describe(a, tries=20000, seed=1):
    """The numbers in Supplementary Table 1 of the paper for one network of arrows."""
    used = a.any(0) | a.any(1)
    b = a[np.ix_(used, used)]
    nodes, arrows = int(used.sum()), int(a.sum())
    found = int(loops(b)) if nodes else 0
    share = float(forward_share(b)) if nodes else 1.0
    p = chance_of_loops(nodes, arrows, found, tries, seed) if tries and nodes and arrows >= 2 * nodes else np.nan
    return dict(nodes=nodes, links=arrows, loops=found, triangles=int(triangles(b)) if nodes else 0, share=share, p=p)
