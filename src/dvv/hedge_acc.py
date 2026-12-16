"""IFRS 9 cash flow hedge of a floating-rate loan with a pay-fixed IRS: effectiveness evidence and IFRS 13 levels.
Hypothetical derivative method. Quantitative evidence only: IFRS 9 has no 80-125% bright line."""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from . import curves as C, instruments as I, market, hullwhite as H, xva
from .curves import add_months

DESIGNATION = dt.date(2021, 1, 4)
YEARS = 5
NOTIONAL = 10_000_000.0


def quarter_ends(first=(2021, 3), last=(2025, 12)):
    out = []
    y, m = first
    while (y, m) <= last:
        end = (dt.date(y + (m // 12), m % 12 + 1, 1) - dt.timedelta(days=1)) if m < 12 else dt.date(y, 12, 31)
        out.append(end)
        m += 3
        if m > 12:
            m -= 12; y += 1
    return out


def snapshot(d, yc, estr, eur6, hist_only=True):
    """Curves on the last data date <= d."""
    dd = yc.index[yc.index <= pd.Timestamp(d)][-1]
    params = [yc.loc[dd, k] for k in C.SVENSSON]
    es = float(estr.loc[:dd].iloc[-1])
    e6 = market.euribor_for(dd, eur6)
    return dd.date(), C.build_eur_curves(dd.date(), params, es, e6)


def float_fixings_lookup(eur6):
    def f(d):
        return float(eur6.loc[:pd.Timestamp(d)].iloc[-1]) / 100.0
    return f


def value_swap(swap: I.IRS, d: dt.date, cur: C.EurCurves, fixing):
    """Dirty fair value (payer, notional-scaled) of remaining flows at d; and cash settled in (none here)."""
    disc, proj = cur.discount, cur.projection
    fd, fl = swap.fixed_dates(), swap.float_dates()
    fixed_pv = sum(I.yf_30360(a, b) * disc.df_date(b) for a, b in zip(fd[:-1], fd[1:]) if b > d)
    fl_pv = 0.0
    for a, b in zip(fl[:-1], fl[1:]):
        if b <= d:
            continue
        tau = I.yf_act360(a, b)
        rate = fixing(a) if a < d else (proj.df_date(a) / proj.df_date(b) - 1.0) / tau
        fl_pv += tau * rate * disc.df_date(b)
    v = swap.notional * (fl_pv - swap.fixed_rate * fixed_pv)
    return v if swap.payer else -v


def settlements(swap: I.IRS, d0: dt.date, d1: dt.date, fixing):
    """Net cash received (payer: float received minus fixed paid) on payment dates in (d0, d1]."""
    fd, fl = swap.fixed_dates(), swap.float_dates()
    fixed = sum(I.yf_30360(a, b) * swap.fixed_rate for a, b in zip(fd[:-1], fd[1:]) if d0 < b <= d1)
    flt = sum(I.yf_act360(a, b) * fixing(a) for a, b in zip(fl[:-1], fl[1:]) if d0 < b <= d1)
    return swap.notional * (flt - fixed)


def par_fixed_rate(swap_template: I.IRS, d, cur, fixing):
    f = lambda k: value_swap(I.IRS(swap_template.start, swap_template.years, k, swap_template.notional, True,
                                   swap_template.float_shift_days), d, cur, fixing)
    return brentq(f, -0.05, 0.2, xtol=1e-14)


def run(yc, estr, eur6, a_hw, sigma_hw, haz_c=0.01, haz_o=0.006, rec=0.4, paths=5000):
    fixing = float_fixings_lookup(eur6)
    d0, cur0 = snapshot(DESIGNATION, yc, estr, eur6)
    hyp = I.IRS(DESIGNATION, YEARS, 0.0, NOTIONAL, True, 0)
    act = I.IRS(DESIGNATION, YEARS, 0.0, NOTIONAL, True, 2)
    # fixed rates: par at designation (inception value 0 for both)
    def at_inception_par(sw):
        return brentq(lambda k: value_swap(I.IRS(sw.start, sw.years, k, sw.notional, True, sw.float_shift_days), d0, cur0,
                                           lambda x: 0.0), -0.05, 0.2, xtol=1e-14)
    hyp.fixed_rate = at_inception_par(hyp)
    act.fixed_rate = at_inception_par(act)
    rows = []
    prev_d = d0
    prev = {"H": 0.0, "S": 0.0, "Scva": 0.0}
    cumH = cumS = cumScva = 0.0
    oci_cum = 0.0
    prevVH = value_swap(hyp, d0, cur0, fixing)
    prevVS = value_swap(act, d0, cur0, fixing)
    prevAdj = 0.0
    for q in quarter_ends():
        dq, cur = snapshot(q, yc, estr, eur6)
        vh = value_swap(hyp, dq, cur, fixing)
        vs = value_swap(act, dq, cur, fixing)
        sh = settlements(hyp, prev_d, dq, fixing)
        ss = settlements(act, prev_d, dq, fixing)
        # credit adjustment of the swap (CVA minus DVA) with Hull-White exposure, fixed a and sigma
        rem_pay = [b for b in act.fixed_dates()[1:] if b > dq]
        t_pay = np.array([((b - dq).days / 365.25) for b in rem_pay])
        taus = np.array([I.yf_30360(a, b) for a, b in zip([dq] + rem_pay[:-1], rem_pay)]) if False else np.ones(len(t_pay))
        adj = 0.0
        if len(t_pay) > 0 and t_pay[-1] > 0.25:
            hw = H.HW(cur.discount, a_hw, sigma_hw)
            npv_unit = vs / NOTIONAL
            kef = xva.effective_strike(hw, t_pay, taus, act.fixed_rate, npv_unit)
            ts, EE, ENE, EEd, ENEd, M = xva.simulate_exposure(hw, float(t_pay[-1]), kef, n_paths=paths, pay_times=t_pay,
                                                              taus=taus, seed=5)
            adj = NOTIONAL * (xva.cva_from_discounted_ee(ts, EEd, haz_c, rec) - xva.cva_from_discounted_ee(ts, ENEd, haz_o, rec))
        dH = (vh - prevVH) + sh
        dS = (vs - prevVS) + ss
        dAdj = -(adj - prevAdj)  # carrying CVA-DVA reduces the swap value
        cumH += dH; cumS += dS; cumScva += dS + dAdj
        # cash flow hedge reserve: lower of cumulative change of the instrument and of the hypothetical derivative (absolute)
        tot_S = cumS
        if np.sign(tot_S) == np.sign(cumH) and cumH != 0:
            oci_new = np.sign(cumH) * min(abs(tot_S), abs(cumH))
        else:
            oci_new = 0.0
        rows.append({"date": str(dq), "FV_swap": vs, "FV_hyp": vh, "settle_swap": ss, "settle_hyp": sh, "dS": dS, "dH": dH,
                     "credit_adj": adj, "d_credit_adj": dAdj, "cum_S": cumS, "cum_H": cumH,
                     "dollar_offset_period": dS / dH if abs(dH) > 1 else np.nan, "dollar_offset_cum": cumS / cumH if abs(cumH) > 1 else np.nan,
                     "oci_cum": oci_new, "oci_change": oci_new - oci_cum,
                     "pnl_ineffective_cum": cumS - oci_new, "pnl_credit_adj_cum": cumScva - cumS})
        oci_cum = oci_new
        prev_d, prevVH, prevVS, prevAdj = dq, vh, vs, adj
    df = pd.DataFrame(rows)
    x, y = df["dH"].values, df["dS"].values
    slope, intercept = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    meta = {"fixed_rate_hyp": hyp.fixed_rate, "fixed_rate_swap": act.fixed_rate,
            "regression_slope": float(slope), "regression_intercept": float(intercept), "regression_r2": r2,
            "n_quarters": len(df)}
    return df, meta


FAIR_VALUE_HIERARCHY = [
    ("EUR IRS (OIS-discounted, Euribor projection)", "Level 2",
     "Inputs are observable swap and Euribor curves; with a government-curve proxy the study uses a proxy for those inputs, "
     "but with real market quotes the level would be 2."),
    ("Cap/floor and European swaption", "Level 2 (3 for illiquid expiry/tenor/strike)",
     "Market normal vols are observable for liquid points; off-grid points or illiquid tenors use extrapolated vols (Level 3). "
     "In this study the volatility is assumed, so the numbers are Level 3 by construction."),
    ("Bermudan swaption (Hull-White)", "Level 2 or 3",
     "Level 2 when the model is calibrated to quoted co-terminal swaption vols and the unobservable mean reversion is not significant to the value; Level 3 when it is. Here the vols are assumed."),
    ("EUR/USD forward and FX option (25-delta, ATM)", "Level 2",
     "Forward points and ATM and risk-reversal vols are quoted; the study uses realised volatility as a proxy, so the vol input is assumed."),
    ("S&P 500 option (1y)", "Level 2",
     "Listed index options are quoted; the 1y vol here is the VIX level (30 day) as a proxy, so assumed."),
    ("Up-and-out barrier option", "Level 3", "Barrier option prices depend on the vol smile and are not quoted."),
    ("CVA/DVA adjustment", "Level 3", "Hazard rates (100 bp and 60 bp) are assumed; with CDS-implied hazards the level would be 2 or 3."),
]
