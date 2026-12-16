"""Curves: Svensson (ECB), EUR discount and Euribor 6M projection curves, USD bootstrap."""
from __future__ import annotations
from dataclasses import dataclass
import datetime as dt
import numpy as np
from scipy.optimize import brentq

SVENSSON = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
SR_NODES = {"SR_3M": 0.25, "SR_6M": 0.5, "SR_1Y": 1, "SR_2Y": 2, "SR_3Y": 3, "SR_5Y": 5, "SR_7Y": 7,
            "SR_10Y": 10, "SR_15Y": 15, "SR_20Y": 20, "SR_30Y": 30}


def svensson_zero(m, p):
    """Svensson zero rate in percent (continuously compounded) for maturity m in years.
    p = (b0, b1, b2, b3, t1, t2) in ECB units (percent, years)."""
    b0, b1, b2, b3, t1, t2 = p
    m = np.maximum(np.asarray(m, dtype=float), 1e-6)
    x1, x2 = m / t1, m / t2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = (1 - np.exp(-x2)) / x2
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x1)) + b3 * (f2 - np.exp(-x2))


def year_frac_365(d0: dt.date, d1: dt.date) -> float:
    return (d1 - d0).days / 365.0


@dataclass
class Curve:
    """Zero curve with continuously compounded rates as function of t (years, ACT/365F)."""
    valuation_date: dt.date
    zero_fn: object  # callable t -> zero rate (decimal, cc)

    def zero(self, t):
        return self.zero_fn(np.asarray(t, dtype=float))

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def df_date(self, d: dt.date) -> float:
        return float(self.df(year_frac_365(self.valuation_date, d)))

    def shifted(self, shift_fn):
        """New curve with zero + shift_fn(t) (shift in decimal)."""
        return Curve(self.valuation_date, lambda t: self.zero_fn(t) + shift_fn(t))

    def fwd_inst(self, t, h=1e-5):
        t = np.asarray(t, dtype=float)
        lo = np.maximum(t - h, 0.0)
        return -(np.log(self.df(t + h)) - np.log(self.df(lo))) / (t + h - lo)


def svensson_curve(valuation_date, params, parallel_shift=0.0):
    p = tuple(float(x) for x in params)
    return Curve(valuation_date, lambda t: svensson_zero(t, p) / 100.0 + parallel_shift)


@dataclass
class EurCurves:
    valuation_date: dt.date
    params: tuple
    estr: float          # percent
    euribor6m: float     # percent
    on_shift: float      # decimal, parallel shift applied so that overnight point = EUR STR
    basis_simple: float  # decimal, Euribor 6M minus simple 6M rate implied by discount curve
    basis_zero: float    # decimal, parallel zero shift of projection curve that reproduces Euribor 6M exactly
    discount: Curve
    projection: Curve


def simple_rate(curve: Curve, d0: dt.date, d1: dt.date) -> float:
    tau = (d1 - d0).days / 360.0
    return (curve.df_date(d0) / curve.df_date(d1) - 1.0) / tau


def add_months(d: dt.date, n: int) -> dt.date:
    y, m = divmod(d.month - 1 + n, 12)
    y += d.year
    import calendar
    return dt.date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def build_eur_curves(valuation_date, params, estr, euribor6m, on_shift=None, basis_zero=None):
    """Discount curve = Svensson AAA curve shifted so the 1-day point equals EUR STR.
    Projection curve = discount curve + parallel zero shift that reproduces Euribor 6M (spot start).
    on_shift / basis_zero may be passed to hold them fixed (risk history)."""
    base = svensson_curve(valuation_date, params)
    if on_shift is None:
        on_shift = estr / 100.0 - float(base.zero(1.0 / 365.0))
    disc = svensson_curve(valuation_date, params, on_shift)
    end = add_months(valuation_date, 6)
    implied = simple_rate(disc, valuation_date, end)
    basis_simple = euribor6m / 100.0 - implied
    if basis_zero is None:
        def f(b):
            pc = disc.shifted(lambda t: b)
            return simple_rate(pc, valuation_date, end) - euribor6m / 100.0
        basis_zero = brentq(f, -0.05, 0.05, xtol=1e-14)
    proj = disc.shifted(lambda t: basis_zero)
    return EurCurves(valuation_date, tuple(params), estr, euribor6m, on_shift, basis_simple, basis_zero, disc, proj)


# ---------------- USD bootstrap -----------------
BILLS = {"1 Mo": 1, "2 Mo": 2, "3 Mo": 3, "4 Mo": 4, "6 Mo": 6}
BONDS = {"1 Yr": 1, "2 Yr": 2, "3 Yr": 3, "5 Yr": 5, "7 Yr": 7, "10 Yr": 10, "20 Yr": 20, "30 Yr": 30}


def bootstrap_usd(par_row, valuation_date):
    """Bootstrap Treasury par yields to cc zero rates. Bills (<= 6M): simple discounting df = 1/(1+y t).
    Notes/bonds: semi-annual par coupons, zero rates linear in time between nodes.
    Returns (Curve, nodes_t, nodes_z, repricing_errors)."""
    nodes_t, nodes_z = [], []
    for k, m in BILLS.items():
        y = par_row.get(k)
        if y is None or np.isnan(y):
            continue
        t = m / 12.0
        df = 1.0 / (1.0 + y / 100.0 * t)
        nodes_t.append(t)
        nodes_z.append(-np.log(df) / t)
    bond_items = [(m, par_row[k] / 100.0) for k, m in BONDS.items() if not np.isnan(par_row.get(k, np.nan))]

    def zinterp(t, nt, nz):
        return np.interp(t, nt, nz)

    for m, c in bond_items:
        times = np.arange(0.5, m + 1e-9, 0.5)

        def f(z):
            nt = np.array(nodes_t + [float(m)])
            nz = np.array(nodes_z + [z])
            zz = zinterp(times, nt, nz)
            dfs = np.exp(-zz * times)
            return c / 2 * dfs.sum() + dfs[-1] - 1.0
        z = brentq(f, -0.1, 0.5, xtol=1e-16, rtol=1e-15)
        nodes_t.append(float(m))
        nodes_z.append(z)
    nt, nz = np.array(nodes_t), np.array(nodes_z)
    curve = Curve(valuation_date, lambda t: np.interp(t, nt, nz))
    errs = {}
    for m, c in bond_items:
        times = np.arange(0.5, m + 1e-9, 0.5)
        dfs = curve.df(times)
        errs[m] = float(c / 2 * dfs.sum() + dfs[-1] - 1.0)
    return curve, nt, nz, errs
