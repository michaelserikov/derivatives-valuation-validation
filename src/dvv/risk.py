"""Constant-maturity portfolio, full revaluation, DV01, historical-simulation VaR/ES and backtests."""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import chi2
from . import curves as C, instruments as I, models
from .curves import SR_NODES, svensson_zero, add_months

NODE_T = np.array(list(SR_NODES.values()), dtype=float)
NODE_NAMES = list(SR_NODES.keys())
KR_T = np.array([1, 2, 5, 10, 20, 30], dtype=float)


def interp_matrix(t, nodes=NODE_T):
    """Linear interpolation weights of node shifts onto times t (flat extrapolation)."""
    t = np.asarray(t, dtype=float)
    W = np.zeros((len(t), len(nodes)))
    for k in range(len(nodes)):
        e = np.zeros(len(nodes))
        e[k] = 1.0
        W[:, k] = np.interp(t, nodes, e)
    return W


def _bach(F, K, vol, T, call):
    s = vol * np.sqrt(T)
    d = (F - K) / s
    if call:
        return (F - K) * ndtr(d) + s * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)
    return (K - F) * ndtr(-d) + s * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)


def _bs(S, K, r, q, vol, T, call):
    F = S * np.exp((r - q) * T)
    s = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    df = np.exp(-r * T)
    if call:
        return df * (F * ndtr(d1) - K * ndtr(d2))
    return df * (K * ndtr(-d2) - F * ndtr(-d1))


class Portfolio:
    """Long 10y payer IRS, short 1y5y payer swaption (normal vol), long 1y EUR call / USD put, long 1y S&P 500 put.
    Time grids come from the schedules at the valuation date (constant maturity). Strikes are set at-the-money on each
    day (par rate, ATM forward, ATM-forward, spot)."""

    def __init__(self, valuation_date, usd_curve, on_shift, basis_zero, norm_vol=0.008, div_yield=0.013,
                 notional=10_000_000.0):
        v = valuation_date
        self.v, self.usd, self.on_shift, self.basis = v, usd_curve, on_shift, basis_zero
        self.norm_vol, self.q, self.N = norm_vol, div_yield, notional
        yf = lambda d: (d - v).days / 365.0
        fd = I.schedule(v, 10, 12)
        self.fix_t = np.array([yf(d) for d in fd])
        self.fix_tau = np.array([I.yf_30360(a, b) for a, b in zip(fd[:-1], fd[1:])])
        ld = I.schedule(v, 10, 6)
        self.fl_t = np.array([yf(d) for d in ld])
        self.fl_tau = np.array([I.yf_act360(a, b) for a, b in zip(ld[:-1], ld[1:])])
        s0 = add_months(v, 12)
        sf = I.schedule(s0, 5, 12)
        self.sw_fix_t = np.array([yf(d) for d in sf])
        self.sw_fix_tau = np.array([I.yf_30360(a, b) for a, b in zip(sf[:-1], sf[1:])])
        sl = I.schedule(s0, 5, 6)
        self.sw_fl_t = np.array([yf(d) for d in sl])
        self.sw_fl_tau = np.array([I.yf_act360(a, b) for a, b in zip(sl[:-1], sl[1:])])
        self.sw_T = yf(s0)
        self.T1 = yf(add_months(v, 12))
        self.usd_z1 = float(usd_curve.zero(self.T1))
        self.usd_df1 = float(usd_curve.df(self.T1))
        allt = [self.fix_t, self.fl_t, self.sw_fix_t, self.sw_fl_t, np.array([self.T1])]
        self.W = {i: interp_matrix(a) for i, a in enumerate(allt)}
        self._allt = allt

    def _dfs(self, params, shifts, which, proj):
        t = self._allt[which]
        z = svensson_zero(t, params)[:, None] / 100.0 + self.on_shift + self.W[which] @ shifts.T
        if proj:
            z = z + self.basis
        return np.exp(-z * t[:, None])

    def strikes(self, params, fx, spx):
        sh = np.zeros((1, len(NODE_T)))
        d = lambda w: self._dfs(params, sh, w, False)
        p = lambda w: self._dfs(params, sh, w, True)
        irs = (self._float_pv(d(1), p(1)) / (self.fix_tau[:, None] * d(0)[1:]).sum(0))[0]
        S, A = self._swap_rate(d(2), d(3), p(3))
        T1 = self.T1
        eurdf1 = d(4)[0, 0]
        F = fx * eurdf1 / self.usd_df1
        return {"irs": float(irs), "swpt": float(S[0]), "fx": float(F), "spx": float(spx)}

    def _float_pv(self, d_fl, p_fl, tau=None):
        tau = self.fl_tau if tau is None else tau
        fwd = (p_fl[:-1] / p_fl[1:] - 1.0) / tau[:, None]
        return (tau[:, None] * fwd * d_fl[1:]).sum(0)

    def _swap_rate(self, d_fix, d_fl, p_fl):
        A = (self.sw_fix_tau[:, None] * d_fix[1:]).sum(0)
        S = self._float_pv(d_fl, p_fl, self.sw_fl_tau) / A
        return S, A

    def value(self, params, shifts, fx, spx, vix, fx_vol, strikes, parts=False):
        """EUR values of the four positions for n scenarios. shifts (n, 11) in decimal; fx, spx, vix arrays (n,)."""
        shifts = np.atleast_2d(shifts)
        n = shifts.shape[0]
        fx, spx, vix = [np.broadcast_to(np.asarray(a, dtype=float), (n,)) for a in (fx, spx, vix)]
        d = lambda w: self._dfs(params, shifts, w, False)
        p = lambda w: self._dfs(params, shifts, w, True)
        d0, d1 = d(0), d(1)
        irs = self.N * (self._float_pv(d1, p(1)) - strikes["irs"] * (self.fix_tau[:, None] * d0[1:]).sum(0))
        S, A = self._swap_rate(d(2), d(3), p(3))
        swpt = -self.N * A * _bach(S, strikes["swpt"], self.norm_vol, self.sw_T, True)
        eurdf1 = d(4)[0]
        F = fx * eurdf1 / self.usd_df1
        fxo_usd = self.usd_df1 * (F * ndtr((np.log(F / strikes["fx"]) + 0.5 * fx_vol ** 2 * self.T1) / (fx_vol * np.sqrt(self.T1)))
                                  - strikes["fx"] * ndtr((np.log(F / strikes["fx"]) - 0.5 * fx_vol ** 2 * self.T1) / (fx_vol * np.sqrt(self.T1))))
        fxo = self.N * fxo_usd / fx
        units = self._units
        put = units * _bs(spx, strikes["spx"], self.usd_z1, self.q, vix / 100.0, self.T1, False) / fx
        out = np.vstack([irs, swpt, fxo, put])
        return out if parts else out.sum(0)

    def set_units(self, fx0, spx0):
        self._units = self.N * fx0 / spx0


def history(yc, fx, sp, vix):
    """Aligned daily history on common dates; returns DataFrame with SR nodes (percent), fx, spx, vix."""
    cols = list(SR_NODES.keys())
    df = yc[cols + C.SVENSSON].join(fx.rename("fx"), how="inner").join(sp.rename("spx"), how="inner").join(vix.rename("vix"), how="inner")
    return df.sort_index()


def scenario_factors(h: pd.DataFrame):
    """One-day changes: node shifts (decimal), fx/spx/vix log returns."""
    cols = list(SR_NODES.keys())
    dn = h[cols].diff().dropna() / 100.0
    lr = np.log(h[["fx", "spx", "vix"]]).diff().dropna()
    return dn, lr


def pnl_scenarios(pf: Portfolio, h, i, window, dn, lr, fx_vol):
    """P&L vector (EUR) of window scenarios applied to the state of day i (row index in h)."""
    row = h.iloc[i]
    params = row[C.SVENSSON].values.astype(float)
    pf.set_units(row["fx"], row["spx"])
    k = pf.strikes(params, row["fx"], row["spx"])
    base = pf.value(params, np.zeros((1, len(NODE_T))), row["fx"], row["spx"], row["vix"], fx_vol, k)[0]
    idx = dn.index[(dn.index <= h.index[i])][-window:]
    sh = dn.loc[idx].values
    r = lr.loc[idx]
    val = pf.value(params, sh, row["fx"] * np.exp(r["fx"].values), row["spx"] * np.exp(r["spx"].values),
                   row["vix"] * np.exp(r["vix"].values), fx_vol, k)
    return val - base, base, k


def realised_vol_series(fx: pd.Series, window=252):
    return (np.log(fx).diff().rolling(window).std() * np.sqrt(252))


def var_es(pnl, var_level=0.99, es_level=0.975):
    loss = -np.asarray(pnl)
    return float(np.quantile(loss, var_level)), float(loss[loss >= np.quantile(loss, es_level)].mean())


def kupiec(n_exc, n, p):
    """Kupiec proportion-of-failures LR test; returns (LR, p-value)."""
    x = n_exc
    if x == 0:
        lr = -2 * (n * np.log(1 - p))
    else:
        ph = x / n
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - ph) - x * np.log(ph)) if x < n else np.inf
    return float(lr), float(1 - chi2.cdf(lr, 1))


def christoffersen_ind(exc):
    """Christoffersen independence LR test on a 0/1 exception series; returns (LR, p-value)."""
    e = np.asarray(exc, dtype=int)
    a, b = e[:-1], e[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    def ll(n_a, n_b, p):
        return (n_a * np.log(1 - p) if n_a else 0.0) + (n_b * np.log(p) if n_b else 0.0)
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    if p in (0.0, 1.0):
        return 0.0, 1.0
    l1 = ll(n00, n01, p01) + ll(n10, n11, p11)
    l0 = ll(n00 + n10, n01 + n11, p)
    lr = max(-2 * (l0 - l1), 0.0)
    return float(lr), float(1 - chi2.cdf(lr, 1))
