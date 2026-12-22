"""The turning history of each real flock, used to fly simulated flocks along the same kind of path."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def main_group(f, near=100.0):
    """Which birds are in the largest group at each time (birds joined by gaps shorter than `near` metres)."""
    g = f["good"]
    out = np.zeros_like(g)
    x, y = f["x"], f["y"]
    for t in np.flatnonzero(g.sum(0) >= 2):
        left = set(np.flatnonzero(g[:, t]).tolist())
        best = []
        while left:
            todo = [left.pop()]
            group = list(todo)
            while todo:
                a = todo.pop()
                close = [b for b in left if (x[a, t] - x[b, t]) ** 2 + (y[a, t] - y[b, t]) ** 2 < near * near]
                left.difference_update(close)
                todo += close
                group += close
            if len(group) > len(best):
                best = group
        if len(best) >= 2:
            out[best, t] = True
    return out


def stretches(mask, least):
    edge = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= least]


def along(f, group, smooth=0.5):
    """Turning rate (rad/s) of the flock's mean direction at every moment with at least two birds; 0 elsewhere."""
    dt = f["dt"]
    speed = np.hypot(f["vx"], f["vy"])
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = np.where(group, f["vx"] / speed, 0), np.where(group, f["vy"] / speed, 0)
    out = np.zeros(group.shape[1])
    for a, b in stretches(group.sum(0) >= 2, int(2 / dt)):
        way = np.unwrap(np.arctan2(uy[:, a:b].sum(0), ux[:, a:b].sum(0)))
        out[a:b] = np.clip(gaussian_filter1d(np.gradient(way, dt), smooth / dt), -2, 2)
    return out


def spread(f, group):
    """Two thirds of all headings are within this angle (rad) of the flock's direction."""
    speed = np.maximum(np.hypot(f["vx"], f["vy"]), 1e-9)
    z = np.where(group, (f["vx"] + 1j * f["vy"]) / speed, 0)
    return float(np.quantile(np.abs(np.angle(z * np.conj(z.sum(0))))[group], 0.68))
