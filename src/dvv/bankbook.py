"""Interest rate risk of an illustrative banking book (EVE and NII) and a small internal capital view.

Shock shapes, EUR sizes, post-shock floor and run-off or constant balance sheet follow the EBA final draft RTS on supervisory
outlier tests (EBA/RTS/2022/10). The balance sheet, client behaviour, credit parameters and correlations are assumptions.
Amounts in million EUR. All positions start at par on the valuation curve, so commercial margins are excluded.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.stats import norm

SHOCK_EUR = {"parallel": 0.0200, "short": 0.0250, "long": 0.0100}
SCEN = ("parallel up", "parallel down", "steepener", "flattener", "short up", "short down")


def shock(name, t, size=SHOCK_EUR):
    t = np.asarray(t, dtype=float)
    s, l = size["short"] * np.exp(-t / 4), size["long"] * (1 - np.exp(-t / 4))
    return {"parallel up": size["parallel"] + 0 * t, "parallel down": -size["parallel"] + 0 * t, "short up": s, "short down": -s,
            "steepener": -0.65 * s + 0.9 * l, "flattener": 0.8 * s - 0.6 * l}[name]


def shocked_curve(curve, name, size=SHOCK_EUR):
    """Shocked zero curve with the maturity-dependent floor (-150 bp rising by 3 bp a year to 0); a lower observed rate stays."""
    def z(t):
        t = np.asarray(t, dtype=float)
        base = curve.zero(t)
        return np.maximum(base + shock(name, t, size), np.minimum(np.minimum(-0.015 + 0.0003 * t, 0.0), base))
    return type(curve)(curve.valuation_date, z)


def par_rate(curve, T, m=1):
    t = np.arange(1, int(round(T * m)) + 1) / m
    d = curve.df(t)
    return float(m * (1 - d[-1]) / d.sum())


def bullet_value(curve0, curve1, T):
    """Value on curve1 of a bullet bond of maturity T that is at par on curve0; money market style below one year."""
    if T < 1 - 1e-9:
        return float(curve1.df(T) / curve0.df(T))
    n = int(np.floor(T + 1e-9)); t = T - np.arange(n)[::-1]          # payment dates, short first period if T is broken
    tau = np.diff(np.concatenate([[0.0], t]))
    d0, d1 = curve0.df(t), curve1.df(t)
    c = (1 - d0[-1]) / (tau * d0).sum()
    return float((c * tau * d1).sum() + d1[-1])


def annuity_profile(years, rate, cpr):
    """Outstanding balance at year ends 0..years of an annuity loan with constant prepayment rate cpr."""
    k = np.arange(years + 1)
    sched = ((1 + rate) ** years - (1 + rate) ** k) / ((1 + rate) ** years - 1)
    return sched * (1 - cpr) ** k


@dataclass
class Book:
    cash: float = 150.0             # overnight
    float_loans: float = 500.0      # next reset in 0.25 years
    mortgages: float = 900.0        # annuities, 20 years remaining, fixed rate
    bonds: float = 250.0            # ladder 1 to 9 years
    sight: float = 800.0            # sight deposits
    term: float = 500.0             # ladder 0.25 to 2 years
    covered: float = 350.0          # ladder 1 to 7 years
    tier1: float = 150.0
    cpr: float = 0.04
    core: float = 0.60              # stable share of the sight deposits
    core_years: int = 8             # core is replicated by a ladder 1..core_years (average life (n + 1) / 2)
    beta: float = 0.30              # pass-through of market rates to sight deposits within the year
    swap: float = 0.0               # notional of a payer swap (pay fixed), receives a floating rate that resets in 0.5 years
    swap_years: int = 10
    cpr_mult: dict = field(default_factory=lambda: {"up": 0.8, "down": 1.2})   # client reaction, assumed


def _ladder(n):
    return np.arange(1, n + 1, dtype=float), np.full(n, 1.0 / n)


def mortgage_value(c0, c1, b: Book, name):
    """Annuity at par on c0 with the base prepayment rate; valued on c1 with the prepayment of the scenario."""
    years = 20
    t = np.arange(1, years + 1)

    def flows(rate, cpr):
        B = annuity_profile(years, rate, cpr)
        return B[:-1] * rate + (B[:-1] - B[1:])
    lo, hi = -0.02, 0.15
    d0 = c0.df(t)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (flows(mid, b.cpr) * d0).sum() < 1 else (lo, mid)
    rate = (lo + hi) / 2
    x = float(shock(name, 5.0)) if name else 0.0
    m = 1.0 if x == 0 else b.cpr_mult["up" if x > 0 else "down"]
    return float((flows(rate, b.cpr * m) * c1.df(t)).sum())


def eve_change(curve, b: Book, name, size=SHOCK_EUR, parts=False):
    """Change of the economic value of equity, run-off balance sheet, own funds excluded."""
    c1 = shocked_curve(curve, name, size)
    v = lambda T: bullet_value(curve, c1, T) - 1.0
    lad = lambda n: float(np.dot(_ladder(n)[1], [v(T) for T in _ladder(n)[0]]))
    p = {"floating loans": b.float_loans * v(0.25), "mortgages": b.mortgages * (mortgage_value(curve, c1, b, name) - 1.0),
         "bonds": b.bonds * lad(9), "sight deposits": -b.sight * b.core * lad(b.core_years),
         "term deposits": -b.term * float(np.mean([v(T) for T in np.arange(0.25, 2.01, 0.25)])),
         "covered bonds": -b.covered * lad(7), "swap": b.swap * (v(0.5) - v(float(b.swap_years)))}
    return p if parts else float(sum(p.values()))


def nii_change(b: Book, shift):
    """Change of the one-year net interest income after an immediate parallel shift, constant balance sheet: each amount that
    reprices at T < 1 year earns or costs the shift for the rest of the year."""
    rest = lambda T: max(1.0 - T, 0.0)
    amort = 1 - annuity_profile(20, 0.035, b.cpr)[1]              # mortgages repaid within the year, on average at mid-year
    a = b.cash * 1.0 + b.float_loans * rest(0.25) + b.mortgages * amort * 0.5
    l = b.sight * b.beta + b.term * float(np.mean([rest(T) for T in np.arange(0.25, 2.01, 0.25)]))
    return float(shift * (a - l + b.swap * rest(0.5)))


def outlier(curve, b: Book, eve_limit=0.15, nii_limit=0.05, size=SHOCK_EUR):
    e = {n: eve_change(curve, b, n, size) for n in SCEN}
    n = {"parallel up": nii_change(b, size["parallel"]), "parallel down": nii_change(b, -size["parallel"])}
    we, wn = min(e.values()) / b.tier1, min(n.values()) / b.tier1
    return {"eve": e, "nii": n, "worst_eve_pct_tier1": 100 * we, "worst_nii_pct_tier1": 100 * wn,
            "eve_outlier": bool(we < -eve_limit), "nii_outlier": bool(wn < -nii_limit)}


# ----------------------------------------------------------------- credit and aggregation
def asrf_ec(ead, pd_, lgd, corr, q=0.999):
    """Unexpected loss of an infinitely granular portfolio (Vasicek)."""
    c = norm.cdf((norm.ppf(pd_) + np.sqrt(corr) * norm.ppf(q)) / np.sqrt(1 - corr))
    return float(ead * lgd * (c - pd_))


def simulate_loss(segments, n=400_000, seed=5):
    """Loss of several segments driven by one common factor. segments: (ead, pd, lgd, corr, number of equal obligors)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2); z = np.concatenate([z, -z])
    loss = np.zeros(len(z))
    for ead, p, l, r, m in segments:
        cp = norm.cdf((norm.ppf(p) - np.sqrt(r) * z) / np.sqrt(1 - r))
        loss += ead * l * rng.binomial(m, cp) / m
    return loss


def aggregate(ec, rho):
    x = np.asarray(ec, dtype=float)
    return float(np.sqrt((1 - rho) * (x ** 2).sum() + rho * x.sum() ** 2))
