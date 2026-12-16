"""CVA and DVA of a payer IRS from Hull-White exposure simulation (single-curve dynamics, multi-curve level at t=0)."""
from __future__ import annotations
import numpy as np
from . import hullwhite as H, models
from .curves import Curve

K365 = H.K365


def swap_terms(years, fixed_freq=1):
    pt = np.arange(1, years + 1, dtype=float)
    return pt, np.ones(len(pt))


def effective_strike(hw: H.HW, pay_times, taus, strike, npv_multi_unit):
    """Strike of the single-curve swap whose time-0 value equals the multi-curve NPV (unit notional)."""
    A = float(np.sum(taus * hw.P0(pay_times)))
    single0 = float(1.0 - hw.P0(pay_times[-1]) - strike * A)
    # value_single(K_eff) = 1 - P(Tn) - K_eff*A = npv_multi
    return (1.0 - float(hw.P0(pay_times[-1])) - npv_multi_unit) / A


def simulate_exposure(hw: H.HW, years, k_eff, grid_per_year=4, n_paths=5000, seed=11, pay_times=None, taus=None, return_se=False):
    """Simulate x on a quarterly grid; return times, EE(t), ENE(t) (undiscounted expectations of max(V,0), max(-V,0))
    of the payer swap per unit notional and the discounted versions, plus mean discounted value."""
    a, s = hw.a, hw.sigma
    rng = np.random.default_rng(seed)
    n = int(np.ceil(years * grid_per_year - 1e-9))
    ts = np.arange(0, n + 1) / grid_per_year
    half = n_paths // 2
    x = np.zeros(2 * half); I_ = np.zeros(2 * half)
    pt, tau_all = swap_terms(int(np.ceil(years))) if pay_times is None else (np.asarray(pay_times, float), np.asarray(taus, float))
    taus = tau_all
    EE, ENE, EEd, ENEd, MEAN_D, MEAN_SE = [], [], [], [], [], []
    for i, t in enumerate(ts):
        if i > 0:
            d = t - ts[i - 1]
            e1, e2 = np.exp(-a * d), np.exp(-2 * a * d)
            vx = s * s * (1 - e2) / (2 * a)
            vi = s * s / (a * a) * (d - 2 * (1 - e1) / a + (1 - e2) / (2 * a))
            cxi = s * s / (2 * a * a) * (1 - e1) ** 2
            L = np.linalg.cholesky(np.array([[vx, cxi], [cxi, vi]]))
            z = rng.standard_normal((half, 2)); z = np.concatenate([z, -z], axis=0)
            inc = z @ L.T
            I_ = I_ + x * (1 - e1) / a + inc[:, 1]
            x = x * e1 + inc[:, 0]
        D = np.exp(-I_ - hw.Phi(t)) if t > 0 else np.ones_like(x)
        rem = pt[pt > t + 1e-9]
        if len(rem) == 0:
            V = np.zeros_like(x)
        else:
            c = k_eff * taus[-len(rem):]
            c[-1] += 1.0
            r = x + hw.phi(t) if t > 0 else np.full_like(x, hw.f0(0.0))
            P = hw.bond(t, rem[None, :], r[:, None])
            V = 1.0 - (c * P).sum(1)
        EE.append(np.maximum(V, 0).mean()); ENE.append(np.maximum(-V, 0).mean())
        EEd.append((D * np.maximum(V, 0)).mean()); ENEd.append((D * np.maximum(-V, 0)).mean())
        MEAN_D.append((D * V).mean())
        pair = 0.5 * ((D * V)[:half] + (D * V)[half:])
        MEAN_SE.append(pair.std(ddof=1) / np.sqrt(half))
    base = (ts, np.array(EE), np.array(ENE), np.array(EEd), np.array(ENEd), np.array(MEAN_D))
    return base + (np.array(MEAN_SE),) if return_se else base


def cva_from_discounted_ee(ts, eed, hazard, recovery):
    """CVA = (1-R) sum EE_d(t_i) [PD(t_i)-PD(t_{i-1})], EE_d discounted expected exposure (EE under numeraire)."""
    pd_ = 1.0 - np.exp(-hazard * ts)
    dpd = np.diff(pd_)
    # average of neighbouring exposures (trapezoid in time) for the interval (t_{i-1}, t_i]
    mid = 0.5 * (eed[1:] + eed[:-1])
    return float((1 - recovery) * np.sum(mid * dpd))


def swaption_strip_ee(hw: H.HW, ts, years, k_eff, payer=True, pay_times=None, taus=None):
    """Discounted expected positive exposure at t_i = value of the payer (receiver) swaption exercised at t_i into the
    remaining swap, by Jamshidian. Closed-form counterpart of the simulation."""
    pt, taus = swap_terms(int(np.ceil(years))) if pay_times is None else (np.asarray(pay_times, float), np.asarray(taus, float))
    out = []
    for t in ts:
        rem = pt[pt > t + 1e-9]
        if len(rem) == 0:
            out.append(0.0); continue
        tau = taus[-len(rem):]
        if t == 0:
            V = 1.0 - float(hw.P0(rem[-1])) - k_eff * float(np.sum(tau * hw.P0(rem)))
            out.append(max(V if payer else -V, 0.0)); continue
        out.append(hw.swaption(t, rem, tau, k_eff, payer=payer))
    return np.array(out)
