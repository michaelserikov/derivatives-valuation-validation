"""Sensitivities-based method (SBM) of the FRTB standardised approach for the study portfolio (Basel MAR21).

Risk classes: general interest rate risk (GIRR, buckets EUR and USD), foreign exchange (USD against the reporting currency
EUR) and equity (S&P 500 as a large-cap advanced-economy index, bucket 12). Delta, vega and curvature, each under the
medium, high and low correlation scenario; the requirement is the largest of the three totals.
Not covered: default risk charge, residual risk add-on, equity repo rate, the optional division of GIRR and FX risk
weights by the square root of two. Every number is per portfolio in EUR.
"""
from __future__ import annotations
import numpy as np
from . import risk

TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30], dtype=float)
RW_GIRR = np.array([1.7, 1.7, 1.6, 1.3, 1.2, 1.1, 1.1, 1.1, 1.1, 1.1]) / 100
RW_FX = 0.15
RW_EQ_INDEX = 0.15
RW_VEGA = {"girr": 1.0, "fx": 1.0, "equity": 0.7778}
GAMMA_GIRR = 0.50
SCENARIOS = ("medium", "high", "low")


def tenor_corr(t=TENORS, theta=0.03, floor=0.40):
    """MAR21.46: exp(-theta |Tk - Tl| / min(Tk, Tl)), floored at 40%."""
    a, b = np.meshgrid(t, t)
    return np.maximum(np.exp(-theta * np.abs(a - b) / np.minimum(a, b)), floor)


def girr_corr():
    """20 x 20 matrix for one currency: ten tenors on the discount curve, then ten on the projection curve."""
    r = tenor_corr()
    return np.block([[r, 0.999 * r], [0.999 * r, r]])


def scenario_corr(rho, scenario):
    """MAR21.6: high = 1.25 rho capped at 100%; low = max(2 rho - 100%, 75% rho). Own terms stay at 100%."""
    r = np.asarray(rho, dtype=float)
    if scenario == "medium":
        return r
    out = np.minimum(1.25 * r, 1.0) if scenario == "high" else np.maximum(2 * r - 1.0, 0.75 * r)
    return np.where(r >= 1.0 - 1e-12, 1.0, out)


def bucket(ws, rho):
    ws = np.atleast_1d(np.asarray(ws, dtype=float))
    return float(np.sqrt(max(ws @ np.atleast_2d(rho) @ ws, 0.0)))


def across(K, S, gamma):
    """Aggregate buckets with one correlation gamma; alternative S if the sum is negative (MAR21.4(5)(b))."""
    K, S = np.asarray(K, dtype=float), np.asarray(S, dtype=float)

    def tot(s):
        return float((K ** 2).sum() + gamma * (s.sum() ** 2 - (s ** 2).sum()))
    v = tot(S)
    if v < 0:
        v = tot(np.maximum(np.minimum(S, K), -K))
    return float(np.sqrt(max(v, 0.0)))


def curvature(up, down, gamma):
    """Curvature charge from CVR up and down per bucket (one risk factor per bucket); gamma is already squared."""
    up, down = np.asarray(up, dtype=float), np.asarray(down, dtype=float)
    Ku, Kd = np.maximum(up, 0), np.maximum(down, 0)
    sel = (Ku > Kd) | ((Ku == Kd) & (up > down))
    K, S = np.where(sel, Ku, Kd), np.where(sel, up, down)
    psi = 1.0 - np.outer(S < 0, S < 0)
    cross = np.outer(S, S) * psi
    v = (K ** 2).sum() + gamma * (cross.sum() - np.trace(cross))
    return float(np.sqrt(max(v, 0.0)))


class RegPortfolio(risk.Portfolio):
    """The constant-maturity portfolio with separate shifts of the EUR discount and projection curve on the FRTB tenors,
    the USD curve, the spot rates and the volatilities."""

    def freeze(self, params, fx, spx, vix, fx_vol):
        self.set_units(fx, spx)
        self.k = self.strikes(params, fx, spx)
        self.state = (np.asarray(params, dtype=float), fx, spx, vix, fx_vol)
        self.WF = {i: risk.interp_matrix(t, TENORS) for i, t in enumerate(self._allt)}
        self._reg = True
        return self

    def _dfs(self, params, shifts, which, proj):
        if not getattr(self, "_reg", False):
            return super()._dfs(params, shifts, which, proj)
        t = self._allt[which]
        s = shifts[:, 10:] if proj else shifts[:, :10]
        z = risk.svensson_zero(t, params)[:, None] / 100.0 + self.on_shift + self.WF[which] @ s.T
        if proj:
            z = z + self.basis
        return np.exp(-z * t[:, None])

    def pv(self, eur=None, usd=0.0, usdeur=0.0, eq=0.0, dvol=(0.0, 0.0, 0.0)):
        """Position values. eur: 20 shifts (decimal); usd: shift of the 1y USD zero rate; usdeur, eq: relative moves of the
        value of one USD in EUR and of the index; dvol: relative moves of swaption, FX and equity volatility."""
        p, fx, spx, vix, fv = self.state
        sh = np.zeros((1, 20)) if eur is None else np.atleast_2d(eur)
        keep = self.usd_z1, self.usd_df1, self.norm_vol
        try:
            self.usd_z1 = keep[0] + usd
            self.usd_df1 = float(np.exp(-self.usd_z1 * self.T1))
            self.norm_vol = keep[2] * (1 + dvol[0])
            return self.value(p, sh, fx / (1 + usdeur), spx * (1 + eq), vix * (1 + dvol[2]), fv * (1 + dvol[1]), self.k, parts=True)[:, 0]
        finally:
            self.usd_z1, self.usd_df1, self.norm_vol = keep


OPTIONS = np.array([False, True, True, True])   # the swap has no optionality and stays out of curvature


def sensitivities(pf: RegPortfolio, bp=1e-4, rel=0.01):
    """Net sensitivities as defined in MAR21.19 to MAR21.26, by position."""
    b = pf.pv()
    eur = np.array([(pf.pv(eur=np.eye(20)[j] * bp) - b) / bp for j in range(20)])
    return {"eur": eur, "usd": (pf.pv(usd=bp) - b) / bp, "fx": (pf.pv(usdeur=rel) - b) / rel, "eq": (pf.pv(eq=rel) - b) / rel,
            "vega": np.array([(pf.pv(dvol=tuple(rel if i == j else 0.0 for i in range(3))) - b)[j + 1] / rel for j in range(3)])}


def sbm(pf: RegPortfolio, weights=None):
    """SBM capital requirement. weights scales the four positions (default: portfolio as it is)."""
    w = np.ones(4) if weights is None else np.asarray(weights, dtype=float)
    s = sensitivities(pf)
    b = pf.pv()
    rw20 = np.tile(RW_GIRR, 2)
    ws_eur, ws_usd = rw20 * (s["eur"] @ w), RW_GIRR[2] * float(s["usd"] @ w)
    ws_fx, ws_eq = RW_FX * float(s["fx"] @ w), RW_EQ_INDEX * float(s["eq"] @ w)
    veg = s["vega"] * w[1:] * np.array([RW_VEGA["girr"], RW_VEGA["fx"], RW_VEGA["equity"]])
    o = OPTIONS * w
    rmax = RW_GIRR.max()

    def cvr(f, x, lin):
        return [-float(o @ (f(sg * x) - b - sg * x * lin)) for sg in (1.0, -1.0)]
    c_eur = cvr(lambda x: pf.pv(eur=np.full(20, x)), rmax, s["eur"].sum(0))
    c_usd = cvr(lambda x: pf.pv(usd=x), rmax, s["usd"])
    c_fx = cvr(lambda x: pf.pv(usdeur=x), RW_FX, s["fx"])
    c_eq = cvr(lambda x: pf.pv(eq=x), RW_EQ_INDEX, s["eq"])
    out = {}
    for sc in SCENARIOS:
        r, g = scenario_corr(girr_corr(), sc), float(scenario_corr(GAMMA_GIRR, sc))
        g2 = float(scenario_corr(GAMMA_GIRR ** 2, sc))
        d = {"delta_girr": across([bucket(ws_eur, r), abs(ws_usd)], [ws_eur.sum(), ws_usd], g), "delta_fx": abs(ws_fx), "delta_equity": abs(ws_eq),
             "vega_girr": abs(veg[0]), "vega_fx": abs(veg[1]), "vega_equity": abs(veg[2]),
             "curvature_girr": curvature([c_eur[0], c_usd[0]], [c_eur[1], c_usd[1]], g2),
             "curvature_fx": max(*c_fx, 0.0), "curvature_equity": max(*c_eq, 0.0)}
        d = {k: float(v) for k, v in d.items()}
        d["total"] = sum(d.values())
        out[sc] = d
    top = max(SCENARIOS, key=lambda q: out[q]["total"])
    return {"scenarios": out, "binding": top, "sbm": out[top]["total"]}
