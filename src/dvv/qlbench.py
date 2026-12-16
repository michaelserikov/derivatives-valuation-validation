"""QuantLib benchmark helpers. QuantLib is used only here, only to check the from-scratch pricers."""
from __future__ import annotations
import datetime as dt
import numpy as np
import QuantLib as ql
from .curves import Curve, add_months, year_frac_365


def qdate(d: dt.date):
    return ql.Date(d.day, d.month, d.year)


def ql_curve(curve: Curve, val: dt.date, years=32):
    """QuantLib DiscountCurve with daily nodes carrying exactly the same discount factors."""
    dates = [val + dt.timedelta(days=i) for i in range(0, int(years * 365) + 1)]
    t = np.array([year_frac_365(val, d) for d in dates])
    dfs = curve.df(t)
    c = ql.DiscountCurve([qdate(d) for d in dates], [float(x) for x in dfs], ql.Actual365Fixed(), ql.NullCalendar())
    c.enableExtrapolation()
    return c


def setup(val: dt.date):
    ql.Settings.instance().evaluationDate = qdate(val)


def ql_irs_npv(val, years, fixed_rate, notional, disc_h, proj_h, payer=True, float_shift_days=0):
    cal = ql.NullCalendar()
    idx = ql.IborIndex("E6M", ql.Period(6, ql.Months), 0, ql.EURCurrency(), cal, ql.Unadjusted, False,
                       ql.Actual360(), proj_h)
    start = qdate(val)
    end = qdate(add_months(val, int(years * 12)))
    fixed_sched = ql.Schedule(start, end, ql.Period(1, ql.Years), cal, ql.Unadjusted, ql.Unadjusted,
                              ql.DateGeneration.Forward, False)
    float_sched = ql.Schedule(start, end, ql.Period(6, ql.Months), cal, ql.Unadjusted, ql.Unadjusted,
                              ql.DateGeneration.Forward, False)
    typ = ql.VanillaSwap.Payer if payer else ql.VanillaSwap.Receiver
    swap = ql.VanillaSwap(typ, notional, fixed_sched, fixed_rate, ql.Thirty360(ql.Thirty360.BondBasis),
                          float_sched, idx, 0.0, ql.Actual360())
    swap.setPricingEngine(ql.DiscountingSwapEngine(disc_h))
    return swap, swap.NPV(), swap.fairRate(), swap.fixedLegBPS()


def ql_cap(val, years, strike, disc_h, proj_h, vol, model, shift=0.03, cap=True):
    cal = ql.NullCalendar()
    idx = ql.IborIndex("E6M", ql.Period(6, ql.Months), 0, ql.EURCurrency(), cal, ql.Unadjusted, False,
                       ql.Actual360(), proj_h)
    start = qdate(add_months(val, 6))
    end = qdate(add_months(val, int(years * 12)))
    sched = ql.Schedule(start, end, ql.Period(6, ql.Months), cal, ql.Unadjusted, ql.Unadjusted,
                        ql.DateGeneration.Forward, False)
    leg = ql.IborLeg([1.0], sched, idx, ql.Actual360(), ql.Unadjusted, [0], [1.0], [0.0])
    inst = ql.Cap(leg, [strike]) if cap else ql.Floor(leg, [strike])
    if model == "bachelier":
        eng = ql.BachelierCapFloorEngine(disc_h, ql.QuoteHandle(ql.SimpleQuote(vol)))
    else:
        eng = ql.BlackCapFloorEngine(disc_h, ql.QuoteHandle(ql.SimpleQuote(vol)), ql.Actual365Fixed(), shift)
    inst.setPricingEngine(eng)
    return inst.NPV()


def ql_swaption(val, expiry_years, tenor_years, strike, disc_h, proj_h, vol, payer=True):
    cal = ql.NullCalendar()
    idx = ql.IborIndex("E6M", ql.Period(6, ql.Months), 0, ql.EURCurrency(), cal, ql.Unadjusted, False,
                       ql.Actual360(), proj_h)
    exp = add_months(val, int(round(expiry_years * 12)))
    start = qdate(exp)
    end = qdate(add_months(exp, int(tenor_years * 12)))
    fs = ql.Schedule(start, end, ql.Period(1, ql.Years), cal, ql.Unadjusted, ql.Unadjusted,
                     ql.DateGeneration.Forward, False)
    ls = ql.Schedule(start, end, ql.Period(6, ql.Months), cal, ql.Unadjusted, ql.Unadjusted,
                     ql.DateGeneration.Forward, False)
    typ = ql.VanillaSwap.Payer if payer else ql.VanillaSwap.Receiver
    swap = ql.VanillaSwap(typ, 1.0, fs, strike, ql.Thirty360(ql.Thirty360.BondBasis), ls, idx, 0.0, ql.Actual360())
    sw = ql.Swaption(swap, ql.EuropeanExercise(start))
    sw.setPricingEngine(ql.BachelierSwaptionEngine(disc_h, ql.QuoteHandle(ql.SimpleQuote(vol)), ql.Actual365Fixed()))
    return sw.NPV()


def ql_fx_option(val, T_years, S, K, dom_h, for_h, vol, call=True):
    maturity = val + dt.timedelta(days=int(round(T_years * 365)))
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    volh = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(qdate(val), ql.NullCalendar(), vol, ql.Actual365Fixed()))
    proc = ql.GarmanKohlagenProcess(spot, for_h, dom_h, volh)
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if call else ql.Option.Put, K),
                           ql.EuropeanExercise(qdate(maturity)))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    return opt.NPV()


def ql_equity_option(val, T_years, S, K, rf_h, q_h, vol, call=True):
    maturity = val + dt.timedelta(days=int(round(T_years * 365)))
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    volh = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(qdate(val), ql.NullCalendar(), vol, ql.Actual365Fixed()))
    proc = ql.BlackScholesMertonProcess(spot, q_h, rf_h, volh)
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if call else ql.Option.Put, K),
                           ql.EuropeanExercise(qdate(maturity)))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    return opt.NPV()


def ql_up_out_call(val, T_years, S, K, B, rf_h, q_h, vol):
    maturity = val + dt.timedelta(days=int(round(T_years * 365)))
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    volh = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(qdate(val), ql.NullCalendar(), vol, ql.Actual365Fixed()))
    proc = ql.BlackScholesMertonProcess(spot, q_h, rf_h, volh)
    opt = ql.BarrierOption(ql.Barrier.UpOut, B, 0.0, ql.PlainVanillaPayoff(ql.Option.Call, K),
                           ql.EuropeanExercise(qdate(maturity)))
    opt.setPricingEngine(ql.AnalyticBarrierEngine(proc))
    return opt.NPV()
