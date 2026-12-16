"""Sensitivities by central bump-and-revalue on the constant-maturity portfolio, and analytic Greeks helpers."""
from __future__ import annotations
import numpy as np
from . import risk, curves as C
from .risk import NODE_T, KR_T

BP = 1e-4
NAMES = ["IRS 10y payer", "Short 1y5y payer swaption", "Long 1y EUR call", "Long 1y S&P 500 put"]


def parallel_shift():
    return np.ones(len(NODE_T)) * BP


def key_rate_shifts():
    """Piecewise-linear hat functions on KR_T (1,2,5,10,20,30y), flat outside; they sum to 1 at every maturity."""
    out = []
    for k in range(len(KR_T)):
        e = np.zeros(len(KR_T)); e[k] = 1.0
        out.append(np.interp(NODE_T, KR_T, e) * BP)
    return np.array(out)


def curve_dv01(pf, params, fx, spx, vix, fx_vol, k, shifts):
    """Value change per +1bp shift (central), per position, shape (4,)."""
    z = np.zeros(len(NODE_T))
    up = pf.value(params, (z + shifts)[None, :], fx, spx, vix, fx_vol, k, parts=True)[:, 0]
    dn = pf.value(params, (z - shifts)[None, :], fx, spx, vix, fx_vol, k, parts=True)[:, 0]
    return (up - dn) / 2.0


def full_report(pf, params, fx, spx, vix, fx_vol, k):
    par = curve_dv01(pf, params, fx, spx, vix, fx_vol, k, parallel_shift())
    kr = np.array([curve_dv01(pf, params, fx, spx, vix, fx_vol, k, s) for s in key_rate_shifts()])  # (6,4)
    return {"parallel_dv01": par, "key_rate_dv01": kr}


def factor_sensitivities(pf, params, fx, spx, vix, fx_vol, k, bump_log=1e-3):
    """Delta and diagonal gamma per risk factor of the total portfolio value (EUR).
    Factors: 11 curve nodes (per 1bp shift), then log fx, log spx, log vix (per log-unit)."""
    n = len(NODE_T)
    f = lambda sh, a, b, c: pf.value(params, sh[None, :], fx * np.exp(a), spx * np.exp(b), vix * np.exp(c), fx_vol, k)[0]
    z = np.zeros(n)
    base = f(z, 0.0, 0.0, 0.0)
    delta, gamma = [], []
    for j in range(n):
        e = np.zeros(n); e[j] = BP
        up, dn = f(e, 0, 0, 0), f(-e, 0, 0, 0)
        delta.append((up - dn) / (2 * BP)); gamma.append((up - 2 * base + dn) / BP ** 2)
    h = bump_log
    for which in range(3):
        a = [0.0, 0.0, 0.0]; a[which] = h
        up, dn = f(z, *a), f(z, *[-x for x in a])
        delta.append((up - dn) / (2 * h)); gamma.append((up - 2 * base + dn) / h ** 2)
    return np.array(delta), np.array(gamma), base


def delta_gamma_pnl(delta, gamma, dx):
    return float(delta @ dx + 0.5 * (gamma * dx * dx).sum())
