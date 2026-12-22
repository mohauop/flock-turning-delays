"""What sets a bird's place in a delay ranking (the lag equation).

Each bird turns towards a weighted average of the others, as it saw them a reaction time ago:

    d(heading_i)/dt = J_i * [ sum_j w_ij heading_j(t - tau_i) - heading_i(t) ] + own_i(t)

For slow turns every bird follows the same turning signal with its own lag L_i, and the lags obey

    L_i - sum_j w_ij L_j = r_i - rbar * h_i

    r_i  = tau_i + 1/J_i                       response time
    pi_i = influence: pi = pi W, sum pi = 1    (how much each bird counts in the group's direction)
    rbar = sum_i pi_i r_i
    h_i  = (S q)_i / (J_i q.S.q), q = pi / J   share in starting turns; S = covariance of the birds' own turning
"""
import numpy as np


def influence(w):
    n = len(w)
    a = np.vstack([np.eye(n) - w.T, np.ones(n)])
    return np.linalg.lstsq(a, np.append(np.zeros(n), 1.0), rcond=None)[0]


def lags(w, rate, tau, s):
    """Lag of every bird, relative to the flock average. The delay method should report lag_j - lag_i for a pair."""
    n = len(w)
    pi = influence(w)
    q = pi / rate
    r = tau + 1 / rate
    power = q @ s @ q
    h = (s @ q) / (rate * power)
    rhs = r - (pi @ r) * h
    lag = np.linalg.lstsq(np.vstack([np.eye(n) - w, np.ones(n)]), np.append(rhs, 0.0), rcond=None)[0]
    return lag - lag.mean(), pi, r, h
