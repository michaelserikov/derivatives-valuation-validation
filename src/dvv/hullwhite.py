"""Hull-White one-factor model: Jamshidian swaption formula, calibration, trinomial tree, Longstaff-Schwartz MC.

Single-curve world: the EUR discount curve is used for discounting and forecasting. Model time is measured in
years of 365.25 days so that annual anniversaries are integers (differences to real dates are at most one day).
dr = (theta(t) - a r) dt + sigma dW, r = x + phi(t), dx = -a x dt + sigma dW.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm
from . import models
from .curves import Curve

K365 = 365.25 / 365.0


class HW:
    def __init__(self, curve: Curve, a: float, sigma: float):
        self.curve, self.a, self.sigma = curve, float(a), float(sigma)

    # curve in model time
    def P0(self, t):
        return self.curve.df(np.asarray(t, dtype=float) * K365)

    def f0(self, t):
        return K365 * self.curve.fwd_inst(np.asarray(t, dtype=float) * K365)

    def B(self, t, T):
        return (1.0 - np.exp(-self.a * (T - t))) / self.a

    def lnA(self, t, T):
        a, s = self.a, self.sigma
        B = self.B(t, T)
        return (np.log(self.P0(T) / self.P0(t)) + B * self.f0(t)
                - s * s / (4 * a) * (1 - np.exp(-2 * a * t)) * B * B)

    def bond(self, t, T, r):
        """P(t,T) given the instantaneous short rate r at t."""
        return np.exp(self.lnA(t, T) - self.B(t, T) * r)

    def phi(self, t):
        return self.f0(t) + self.sigma ** 2 / (2 * self.a ** 2) * (1 - np.exp(-self.a * t)) ** 2

    def Phi(self, t):
        """Integral of phi from 0 to t."""
        a, s = self.a, self.sigma
        return -np.log(self.P0(t)) + s * s / (2 * a * a) * (t - 2 * (1 - np.exp(-a * t)) / a + (1 - np.exp(-2 * a * t)) / (2 * a))

    # ------------- Jamshidian -------------
    def zbp(self, T, S, X, put=True):
        a, s = self.a, self.sigma
        sp = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a)) * self.B(T, S)
        h = np.log(self.P0(S) / (self.P0(T) * X)) / sp + sp / 2
        if put:
            return X * self.P0(T) * norm.cdf(-h + sp) - self.P0(S) * norm.cdf(-h)
        return self.P0(S) * norm.cdf(h) - X * self.P0(T) * norm.cdf(h - sp)

    def swaption(self, T0, pay_times, taus, strike, payer=True):
        """European swaption exercised at T0 into a swap with fixed payments at pay_times (> T0).
        Unit notional. Floating leg valued as P(T0) - P(Tn) (single curve)."""
        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0
        pt = np.asarray(pay_times, dtype=float)
        f = lambda r: float(np.sum(c * self.bond(T0, pt, r)) - 1.0)
        rs = brentq(f, -1.0, 1.0, xtol=1e-14)
        X = self.bond(T0, pt, rs)
        vals = [self.zbp(T0, pt[i], X[i], put=payer) for i in range(len(pt))]
        return float(np.sum(c * np.array(vals)))

    # ------------- exercise value -------------
    def payer_swap_value(self, t, pay_times, taus, strike, r):
        """Value at time t of a payer swap (single curve) given short rate r; r may be an array."""
        c = strike * np.asarray(taus, dtype=float)
        c[-1] += 1.0
        pt = np.asarray(pay_times, dtype=float)
        r = np.asarray(r, dtype=float)
        P = self.bond(t, pt[None, :], r[..., None])
        return 1.0 - (c * P).sum(axis=-1)


def single_curve_forward_swap(curve: Curve, T0, pay_times, taus):
    """Par rate and annuity of the swap starting at T0 with fixed payments at pay_times (model time)."""
    P0 = lambda t: curve.df(np.asarray(t, dtype=float) * K365)
    ann = float(np.sum(np.asarray(taus) * P0(np.asarray(pay_times))))
    return float((P0(T0) - P0(pay_times[-1])) / ann), ann


def market_cosetup(curve: Curve, norm_vol: float, specs=((1, 5), (2, 4), (3, 3), (4, 2), (5, 1))):
    """Co-terminal European payer swaptions (expiry, tenor) at ATM with normal vol: market prices and swap data."""
    out = []
    for e, n in specs:
        pt = np.arange(e + 1, e + n + 1, dtype=float)
        taus = np.ones(n)
        S, ann = single_curve_forward_swap(curve, float(e), pt, taus)
        price = models.bachelier(S, S, norm_vol, e * K365, True, ann)
        out.append({"expiry": e, "tenor": n, "pay_times": pt, "taus": taus, "strike": S, "annuity": ann, "price": price})
    return out


def calibrate(curve: Curve, norm_vol: float, specs=((1, 5), (2, 4), (3, 3), (4, 2), (5, 1)), a0=0.05, s0=0.01):
    mk = market_cosetup(curve, norm_vol, specs)

    def resid(x):
        hw = HW(curve, x[0], x[1])
        return [hw.swaption(m["expiry"], m["pay_times"], m["taus"], m["strike"]) / m["price"] - 1.0 for m in mk]

    sol = least_squares(resid, [a0, s0], bounds=([1e-4, 1e-4], [0.5, 0.05]), xtol=1e-12, ftol=1e-12)
    return float(sol.x[0]), float(sol.x[1]), mk, sol


# ---------------- trinomial tree ----------------
def tree_price(hw: HW, exercise_times, pay_times, taus, strike, steps_per_year=12, payer=True):
    """Bermudan (or European if one exercise time) swaption on a Hull-White trinomial tree.
    exercise_times must be integer years (model time); swap pays fixed at pay_times (> exercise)."""
    a, s = hw.a, hw.sigma
    T_end = float(max(exercise_times))
    n = int(round(T_end * steps_per_year))
    dt = T_end / n
    V = s * s * (1 - np.exp(-2 * a * dt)) / (2 * a)
    dx = np.sqrt(3 * V)
    M = np.exp(-a * dt) - 1.0
    jmax = int(np.ceil(0.184 / (1 - np.exp(-a * dt))))
    jmax = min(jmax, n + 1)
    js = np.arange(-jmax, jmax + 1)

    def probs(j):
        j = float(j)
        if j == jmax:
            return j - 2, j - 1, j, (1 / 6 + (j * j * M * M + j * M) / 2, -1 / 3 - j * j * M * M - 2 * j * M,
                                   7 / 6 + (j * j * M * M + 3 * j * M) / 2)
        if j == -jmax:
            return j, j + 1, j + 2, (7 / 6 + (j * j * M * M - 3 * j * M) / 2, -1 / 3 - j * j * M * M + 2 * j * M,
                                    1 / 6 + (j * j * M * M - j * M) / 2)
        return j - 1, j, j + 1, (1 / 6 + (j * j * M * M - j * M) / 2, 2 / 3 - j * j * M * M, 1 / 6 + (j * j * M * M + j * M) / 2)

    # Arrow-Debreu prices and alphas
    alphas = np.zeros(n + 1)
    Q = {0: np.zeros(2 * jmax + 1)}
    Q[0][jmax] = 1.0
    trans = []
    for j in js:
        lo, mid, hi, (pd_, pm_, pu_) = probs(j)
        trans.append((int(lo) + jmax, int(mid) + jmax, int(hi) + jmax, (pd_, pm_, pu_)))
    for i in range(n + 1):
        q = Q[i]
        alphas[i] = (np.log(np.sum(q * np.exp(-js * dx * dt))) - np.log(hw.P0((i + 1) * dt))) / dt
        if i == n:
            break
        qn = np.zeros_like(q)
        disc = np.exp(-(alphas[i] + js * dx) * dt) * q
        for k, (lo, mid, hi, (pd_, pm_, pu_)) in enumerate(trans):
            w = disc[k]
            if w == 0.0:
                continue
            qn[lo] += w * pd_
            qn[mid] += w * pm_
            qn[hi] += w * pu_
        Q[i + 1] = qn
    ex_idx = {int(round(t / dt)): float(t) for t in exercise_times}
    sign = 1.0 if payer else -1.0
    vals = np.zeros(2 * jmax + 1)
    for i in range(n, -1, -1):
        if i < n:
            nxt = vals
            cont = np.zeros_like(nxt)
            for k, (lo, mid, hi, (pd_, pm_, pu_)) in enumerate(trans):
                cont[k] = pd_ * nxt[lo] + pm_ * nxt[mid] + pu_ * nxt[hi]
            vals = cont * np.exp(-(alphas[i] + js * dx) * dt)
        if i in ex_idx:
            t = ex_idx[i]
            pt = np.array([p for p in pay_times if p > t + 1e-9])
            tau = np.asarray(taus)[-len(pt):]
            R = alphas[i] + js * dx  # rate over one step; convert to the instantaneous short rate exactly
            r_node = (R * dt + hw.lnA(t, t + dt)) / hw.B(t, t + dt)
            ex = np.maximum(sign * hw.payer_swap_value(t, pt, tau, strike, r_node), 0.0)
            vals = np.maximum(vals, ex)
    return float(vals[jmax])


# ---------------- Longstaff-Schwartz ----------------
def lsmc_price(hw: HW, exercise_times, pay_times, taus, strike, n_paths=200_000, seed=7, degree=4, payer=True):
    """Bermudan swaption by Longstaff-Schwartz. x and the integral of x are simulated exactly between
    exercise dates, discounting is exact: no time-discretisation error. Returns (price, standard error)."""
    a, s = hw.a, hw.sigma
    rng = np.random.default_rng(seed)
    ts = np.array(sorted(exercise_times), dtype=float)
    half = n_paths // 2
    x = np.zeros(2 * half)
    I = np.zeros(2 * half)
    X, D = [], []
    prev = 0.0
    for t in ts:
        d = t - prev
        e1, e2 = np.exp(-a * d), np.exp(-2 * a * d)
        vx = s * s * (1 - e2) / (2 * a)
        vi = s * s / (a * a) * (d - 2 * (1 - e1) / a + (1 - e2) / (2 * a))
        cxi = s * s / (2 * a * a) * (1 - e1) ** 2
        cov = np.array([[vx, cxi], [cxi, vi]])
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((half, 2))
        z = np.concatenate([z, -z], axis=0)
        inc = z @ L.T
        I = I + x * (1 - e1) / a + inc[:, 1]
        x = x * e1 + inc[:, 0]
        X.append(x.copy())
        D.append(np.exp(-I - hw.Phi(t)))
        prev = t
    sign = 1.0 if payer else -1.0
    cash = np.zeros(2 * half)  # discounted (to 0) value of the exercise decision chosen so far
    for k in range(len(ts) - 1, -1, -1):
        t = ts[k]
        pt = np.array([p for p in pay_times if p > t + 1e-9])
        tau = np.asarray(taus)[-len(pt):]
        r = X[k] + hw.phi(t)
        ex = np.maximum(sign * hw.payer_swap_value(t, pt, tau, strike, r), 0.0) * D[k]
        if k == len(ts) - 1:
            cash = ex
            continue
        itm = ex > 0
        if itm.sum() > degree + 2:
            xs = X[k][itm]
            coef = np.polynomial.polynomial.polyfit(xs, cash[itm], degree)
            cont = np.polynomial.polynomial.polyval(xs, coef)
            do = ex[itm] > cont
            idx = np.where(itm)[0][do]
            cash[idx] = ex[idx]
    pair = 0.5 * (cash[:half] + cash[half:])
    return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(half))
