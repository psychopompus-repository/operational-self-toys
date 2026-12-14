"""Proposition 5 toy: a label-blind boundary of the self.

The agent acts in closed loop. Six variables are observed as plain time series:
three that its actions move (gains 1.0, 0.3, 0.1) and three that it does not move
(the true exogenous drift w, a second noisy estimate of it, and an unrelated AR(1) wind).
The estimator never sees what a variable is called. For each variable z it computes

    chi_d(z) = I(d_t ; z_{t+1} | z_t)      (d = the agent's own exploratory dither)
    chi_a(z) = I(a_t ; z_{t+1} | z_t)      (a = the whole action, the H3 of my first draft)

from sample covariances (Gaussian CMI, nats) and flags z as "mine" if 2*T*chi > chi2(1) quantile 0.999.
Reported: how often the set of flagged variables equals exactly the set of movers.
Everything linear-Gaussian, fixed seeds.  Run:  python3 prop5_boundary.py
"""
import math, sys, time
import numpy as np
from scipy.stats import chi2

G = np.array([1.0, 0.3, 0.1])      # gains of the three movable parts
NAMES = ["mover g=1.0", "mover g=0.3", "mover g=0.1", "drift w (AR2)", "estimate of w", "unrelated AR1"]


def simulate(T, reps, beta=0.5, sd_d=0.3, sd_nu=0.3, g_world=1.0, seed=0):
    rng = np.random.default_rng(seed)
    d = sd_d * rng.standard_normal((T, reps))
    a = np.zeros((T, reps))
    Z = np.zeros((6, T, reps))
    x = np.zeros((3, reps)); a_prev = np.zeros(reps)
    w1 = np.zeros(reps); w2 = np.zeros(reps); u = np.zeros(reps)
    for t in range(T):
        w = 0.5 * w1 + 0.4 * w2 + 0.3 * rng.standard_normal(reps)      # exogenous drift, AR(2)
        do = -g_world * a_prev + w + sd_nu * rng.standard_normal(reps)  # increment the agent reacts to
        a_t = -beta * do + d[t]                                         # closed loop + dither
        x = 0.9 * x + G[:, None] * a_prev[None, :] + rng.standard_normal((3, reps))   # parts the action moves
        est = w + 0.3 * rng.standard_normal(reps)                       # a second, noisy reading of w
        u = 0.9 * u + 0.3 * rng.standard_normal(reps)                   # unrelated wind
        Z[0:3, t] = x; Z[3, t] = w; Z[4, t] = est; Z[5, t] = u
        a[t] = a_t
        w2, w1, a_prev = w1, w, a_t
    return a, d, Z


def cmi_batch(u, z):
    """I(u_t; z_{t+1} | z_t) for every column (rep). u, z: (T, reps). Gaussian formula."""
    ut, z1, z0 = u[:-1], z[1:], z[:-1]
    def c(p, q):
        return ((p - p.mean(0)) * (q - q.mean(0))).mean(0)
    suu, s11, s00 = c(ut, ut), c(z1, z1), c(z0, z0)
    su1, su0, s10 = c(ut, z1), c(ut, z0), c(z1, z0)
    # det of the 3x3 covariance of (u, z1, z0) and of the 2x2 blocks
    det3 = (suu * (s11 * s00 - s10 ** 2) - su1 * (su1 * s00 - s10 * su0) + su0 * (su1 * s10 - s11 * su0))
    det_u0 = suu * s00 - su0 ** 2
    det_10 = s11 * s00 - s10 ** 2
    return 0.5 * (np.log(det_u0) + np.log(det_10) - np.log(s00) - np.log(det3))


def main(reps=200, Tmax=100_000):
    t0 = time.time()
    a, d, Z = simulate(Tmax, reps, seed=11)
    print(f"simulated {Tmax} steps x {reps} runs in {time.time()-t0:.0f}s")
    truth = np.array([1, 1, 1, 0, 0, 0], bool)
    out = {}
    print("\nMean chi (nats) at T = 100000, averaged over runs:")
    print(f"{'variable':16s} {'chi_dither':>12s} {'chi_action':>12s}")
    for i, nm in enumerate(NAMES):
        cd = cmi_batch(d, Z[i]).mean(); ca = cmi_batch(a, Z[i]).mean()
        print(f"{nm:16s} {cd:12.6f} {ca:12.6f}")
    print("\nFraction of runs in which the flagged set equals exactly the set of movers")
    print("(threshold: 2*T*chi > chi2(1) 0.999 quantile = 10.83)")
    print(f"{'T':>8s} {'dither':>8s} {'action':>8s}   per-variable flag rate, dither / action")
    for T in (2000, 5000, 10000, 20000, 50000, 100000):
        thr = chi2.ppf(0.999, 1) / (2 * T)
        flags_d = np.stack([cmi_batch(d[:T], Z[i, :T]) > thr for i in range(6)])   # (6, reps)
        flags_a = np.stack([cmi_batch(a[:T], Z[i, :T]) > thr for i in range(6)])
        ok_d = (flags_d == truth[:, None]).all(0).mean()
        ok_a = (flags_a == truth[:, None]).all(0).mean()
        rd = " ".join(f"{x:.2f}" for x in flags_d.mean(1)); ra = " ".join(f"{x:.2f}" for x in flags_a.mean(1))
        print(f"{T:8d} {ok_d:8.3f} {ok_a:8.3f}   {rd}  /  {ra}")
    print(f"\n(elapsed {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
