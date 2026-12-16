"""Pricing suite and independent validation checks. Every check returns a row with value, reference, difference,
tolerance and pass flag; all numbers shown in the report come from these rows."""
from __future__ import annotations
import datetime as dt
import numpy as np
import QuantLib as ql
from . import curves as C, instruments as I, models, hullwhite as H, qlbench as Q
from .curves import add_months, year_frac_365

NOTIONAL = 10_000_000.0


def row(name, mine, ref, tol, kind="abs", note=""):
    diff = abs(mine - ref)
    metric = diff / abs(ref) if kind == "rel" and ref != 0 else diff
    return {"check": name, "value": float(mine), "reference": float(ref), "difference": float(diff),
            "metric": float(metric), "tolerance": float(tol), "tolerance_type": kind, "passed": bool(metric <= tol), "note": note}


class Ctx:
    def __init__(self, mk):
        self.mk = mk
        self.v = mk.valuation_date
        self.e = mk.eur
        self.d, self.p = mk.eur.discount, mk.eur.projection
        Q.setup(self.v)
        self.dh = ql.YieldTermStructureHandle(Q.ql_curve(self.d, self.v))
        self.ph = ql.YieldTermStructureHandle(Q.ql_curve(self.p, self.v))
        self.usdh = ql.YieldTermStructureHandle(Q.ql_curve(mk.usd, self.v))
        self.divh = ql.YieldTermStructureHandle(ql.FlatForward(Q.qdate(self.v), mk.div_yield, ql.Actual365Fixed()))

    def T_of(self, months):
        mat = add_months(self.v, months)
        return mat, year_frac_365(self.v, mat)


# ------------------------------------------------------------------ pricing
def price_all(mk, mc_paths=100_000):
    cx = Ctx(mk)
    v, d, p = cx.v, cx.d, cx.p
    out = {"irs": {}, "capfloor": {}, "swaption": {}, "fx": {}, "equity": {}}
    for yrs in (5, 10):
        par = I.IRS(v, yrs, 0.0, NOTIONAL).par_rate(d, p)
        sw = I.IRS(v, yrs, 0.03, NOTIONAL)
        out["irs"][f"{yrs}y"] = {"par_rate": par, "annuity": sw.annuity(d), "npv_payer_3pct": sw.npv(d, p),
                                 "npv_payer_at_par": I.IRS(v, yrs, par, NOTIONAL).npv(d, p)}
    atm = I.cap_atm_strike(v, 5, d, p)
    out["capfloor"]["atm_strike"] = atm
    for label, k in (("ATM", atm), ("ATM+100bp", atm + 0.01), ("ATM-100bp", atm - 0.01)):
        for model, vol in (("bachelier", mk.norm_vol), ("shifted_black", mk.black_vol_shifted)):
            m = "bachelier" if model == "bachelier" else "black"
            out["capfloor"][f"{label}|{model}"] = {
                "strike": k, "cap": I.cap_floor_price(v, 5, k, d, p, vol, m, mk.black_shift, True, NOTIONAL),
                "floor": I.cap_floor_price(v, 5, k, d, p, vol, m, mk.black_shift, False, NOTIONAL)}
    for e_, t_ in ((1, 5), (5, 5)):
        pay, S, A = I.swaption_price(v, e_, t_, 0.0, d, p, mk.norm_vol, True, NOTIONAL)
        pay, S, A = I.swaption_price(v, e_, t_, S, d, p, mk.norm_vol, True, NOTIONAL)
        rec = I.swaption_price(v, e_, t_, S, d, p, mk.norm_vol, False, NOTIONAL)[0]
        out["swaption"][f"{e_}y{t_}y"] = {"forward_rate": S, "annuity": A, "payer": pay, "receiver": rec,
                                         "normal_vol_bp": mk.norm_vol * 1e4}
    # FX
    T1_date, T1 = cx.T_of(12)
    S0 = mk.eurusd
    rd, rf = float(mk.usd.zero(T1)), float(d.zero(T1))
    F = I.fx_forward(S0, mk.usd, d, T1)
    k25c = models.strike_from_spot_delta(S0, rd, rf, mk.fx_vol, T1, 0.25, True)
    k25p = models.strike_from_spot_delta(S0, rd, rf, mk.fx_vol, T1, -0.25, False)
    out["fx"] = {"spot": S0, "forward_1y": F, "vol": mk.fx_vol, "usd_zero_1y": rd, "eur_zero_1y": rf,
                 "forward_points": F - S0}
    for label, k in (("ATM-forward", F), ("25-delta call", k25c), ("25-delta put", k25p)):
        c = models.garman_kohlhagen(S0, k, rd, rf, mk.fx_vol, T1, True)
        pt = models.garman_kohlhagen(S0, k, rd, rf, mk.fx_vol, T1, False)
        out["fx"][label] = {"strike": k, "call_usd_per_eur": c, "put_usd_per_eur": pt,
                            "call_pct_notional": c / S0 * 100, "call_eur_10m": c * NOTIONAL / S0}
    # equity
    S, vol = mk.spx, mk.vix / 100.0
    for label, months in (("3m", 3), ("1y", 12)):
        mat, T = cx.T_of(months)
        r = float(mk.usd.zero(T))
        out["equity"][label] = {"T": T, "r": r, "call": models.black_scholes(S, S, r, mk.div_yield, vol, T, True),
                                "put": models.black_scholes(S, S, r, mk.div_yield, vol, T, False)}
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    B = 1.2 * S
    (mcp, mcse), (vc, vp, vse) = models.mc_up_out_call(S, S, B, r, mk.div_yield, vol, T, mc_paths, return_vanilla=True)
    out["equity"]["barrier_up_out_call_1y"] = {"barrier": B, "mc_price": mcp, "mc_se": mcse,
                                               "vanilla_call": out["equity"]["1y"]["call"]}
    return out


# ------------------------------------------------------------------ validation
def bench_rows(mk, mc_paths=200_000):
    cx = Ctx(mk)
    v, d, p, dh, ph = cx.v, cx.d, cx.p, cx.dh, cx.ph
    rows = []
    for yrs in (5, 10):
        for payer in (True, False):
            mine = I.IRS(v, yrs, 0.03, NOTIONAL, payer).npv(d, p)
            _, ref, fair, _ = Q.ql_irs_npv(v, yrs, 0.03, NOTIONAL, dh, ph, payer)
            rows.append(row(f"IRS {yrs}y {'payer' if payer else 'receiver'} NPV", mine, ref, 1e-6 * NOTIONAL, "abs",
                            "tolerance 1e-6 x notional"))
        rows.append(row(f"IRS {yrs}y par rate", I.IRS(v, yrs, 0.0, NOTIONAL).par_rate(d, p),
                        Q.ql_irs_npv(v, yrs, 0.03, NOTIONAL, dh, ph)[2], 1e-10, "abs"))
    atm = I.cap_atm_strike(v, 5, d, p)
    for model, vol in (("bachelier", mk.norm_vol), ("black", mk.black_vol_shifted)):
        for label, k in (("ATM", atm), ("ATM+100bp", atm + 0.01), ("ATM-100bp", atm - 0.01)):
            for cap in (True, False):
                mine = I.cap_floor_price(v, 5, k, d, p, vol, model, mk.black_shift, cap)
                ref = Q.ql_cap(v, 5, k, dh, ph, vol, model, mk.black_shift, cap)
                rows.append(row(f"{'Cap' if cap else 'Floor'} 5y {label} {'Bachelier' if model == 'bachelier' else 'shifted Black'}",
                                mine, ref, 1e-6, "rel"))
    for e_, t_ in ((1, 5), (5, 5)):
        S = I.swaption_price(v, e_, t_, 0.0, d, p, mk.norm_vol)[1]
        for payer in (True, False):
            mine = I.swaption_price(v, e_, t_, S, d, p, mk.norm_vol, payer)[0]
            ref = Q.ql_swaption(v, e_, t_, S, dh, ph, mk.norm_vol, payer)
            rows.append(row(f"Swaption {e_}y{t_}y {'payer' if payer else 'receiver'} ATM (Bachelier)", mine, ref, 1e-6, "rel"))
    S0 = mk.eurusd
    mat, T1 = cx.T_of(12)
    rd, rf = float(mk.usd.zero(T1)), float(d.zero(T1))
    F = I.fx_forward(S0, mk.usd, d, T1)
    k25c = models.strike_from_spot_delta(S0, rd, rf, mk.fx_vol, T1, 0.25, True)
    k25p = models.strike_from_spot_delta(S0, rd, rf, mk.fx_vol, T1, -0.25, False)
    for label, k, call in (("ATM-forward call", F, True), ("ATM-forward put", F, False), ("25-delta call", k25c, True),
                           ("25-delta put", k25p, False)):
        mine = models.garman_kohlhagen(S0, k, rd, rf, mk.fx_vol, T1, call)
        ref = Q.ql_fx_option(v, T1, S0, k, cx.usdh, cx.dh, mk.fx_vol, call)
        rows.append(row(f"FX option 1y {label}", mine, ref, 1e-8, "abs", "USD per 1 EUR"))
    Sx, vol = mk.spx, mk.vix / 100.0
    for months in (3, 12):
        mat, T = cx.T_of(months)
        r = float(mk.usd.zero(T))
        for call in (True, False):
            mine = models.black_scholes(Sx, Sx, r, mk.div_yield, vol, T, call)
            ref = Q.ql_equity_option(v, T, Sx, Sx, cx.usdh, cx.divh, vol, call)
            rows.append(row(f"Equity option {months}m ATM {'call' if call else 'put'}", mine, ref, 1e-8, "abs", "USD per index unit"))
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    B = 1.2 * Sx
    (mcp, se), _ = models.mc_up_out_call(Sx, Sx, B, r, mk.div_yield, vol, T, mc_paths, return_vanilla=True)
    ref = Q.ql_up_out_call(v, T, Sx, Sx, B, cx.usdh, cx.divh, vol)
    rr = row("Up-and-out call 1y (barrier 120%), MC vs analytic", mcp, ref, 3 * se, "abs", f"MC standard error {se:.4f}, tolerance 3 SE")
    rr["se"] = se
    rr["z"] = (mcp - ref) / se
    rows.append(rr)
    return rows


def parity_rows(mk, mc_paths=200_000):
    cx = Ctx(mk)
    v, d, p = cx.v, cx.d, cx.p
    rows = []
    atm = I.cap_atm_strike(v, 5, d, p)
    for k in (atm - 0.01, atm, atm + 0.01):
        for model, vol in (("bachelier", mk.norm_vol), ("black", mk.black_vol_shifted)):
            cap = I.cap_floor_price(v, 5, k, d, p, vol, model, mk.black_shift, True)
            flo = I.cap_floor_price(v, 5, k, d, p, vol, model, mk.black_shift, False)
            tot = 0.0
            for c in I.cap_schedule(v, 5):
                tau = I.yf_act360(c.start, c.end)
                fwd = (p.df_date(c.start) / p.df_date(c.end) - 1) / tau
                tot += tau * d.df_date(c.end) * (fwd - k)
            rows.append(row(f"Cap-floor parity 5y K={k * 100:.2f}% {model}", cap - flo, tot, 1e-10, "abs"))
    for e_, t_ in ((1, 5), (5, 5)):
        S = I.swaption_price(v, e_, t_, 0.0, d, p, mk.norm_vol)[1]
        for dk in (-0.005, 0.0, 0.005):
            pay, Sf, A = I.swaption_price(v, e_, t_, S + dk, d, p, mk.norm_vol, True)
            rec = I.swaption_price(v, e_, t_, S + dk, d, p, mk.norm_vol, False)[0]
            rows.append(row(f"Swaption parity {e_}y{t_}y K=S{dk * 1e4:+.0f}bp", pay - rec, A * (Sf - (S + dk)), 1e-10, "abs"))
    S0 = mk.eurusd
    mat, T1 = cx.T_of(12)
    rd, rf = float(mk.usd.zero(T1)), float(d.zero(T1))
    F = I.fx_forward(S0, mk.usd, d, T1)
    for k in (0.95 * F, F, 1.05 * F):
        c = models.garman_kohlhagen(S0, k, rd, rf, mk.fx_vol, T1, True)
        pp = models.garman_kohlhagen(S0, k, rd, rf, mk.fx_vol, T1, False)
        rows.append(row(f"FX put-call parity K={k:.4f}", c - pp, np.exp(-rd * T1) * (F - k), 1e-10, "abs"))
    for months in (3, 12):
        mat, T = cx.T_of(months)
        r = float(mk.usd.zero(T))
        for kf in (0.9, 1.0, 1.1):
            k = kf * mk.spx
            c = models.black_scholes(mk.spx, k, r, mk.div_yield, mk.vix / 100, T, True)
            pp = models.black_scholes(mk.spx, k, r, mk.div_yield, mk.vix / 100, T, False)
            rows.append(row(f"Equity parity {months}m K={kf:.0%} S", c - pp, mk.spx * np.exp(-mk.div_yield * T) - k * np.exp(-r * T),
                            1e-10 * mk.spx, "abs", "tolerance 1e-10 x spot"))
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    _, (vc, vp, vse) = models.mc_up_out_call(mk.spx, mk.spx, 1.2 * mk.spx, r, mk.div_yield, mk.vix / 100, T, mc_paths, return_vanilla=True)
    exact = mk.spx * np.exp(-mk.div_yield * T) - mk.spx * np.exp(-r * T)
    rr = row("MC put-call parity 1y ATM (same paths)", vc - vp, exact, 3 * vse, "abs", f"standard error {vse:.4f}, tolerance 3 SE")
    rr["z"] = (vc - vp - exact) / vse
    rows.append(rr)
    return rows


def greek_rows(mk):
    cx = Ctx(mk)
    v, d, p = cx.v, cx.d, cx.p
    rows = []
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    S, K, vol, q = mk.spx, mk.spx, mk.vix / 100, mk.div_yield
    for call in (True, False):
        an = models.bs_greeks(S, K, r, q, vol, T, call)
        b = models.bump_greeks(lambda x: models.black_scholes(x, K, r, q, vol, T, call), S, 1e-3)
        vb = (models.black_scholes(S, K, r, q, vol + 1e-4, T, call) - models.black_scholes(S, K, r, q, vol - 1e-4, T, call)) / 2e-4
        tag = "call" if call else "put"
        rows += [row(f"Equity 1y ATM {tag} delta", an["delta"], b["delta"], 1e-4, "rel"),
                 row(f"Equity 1y ATM {tag} gamma", an["gamma"], b["gamma"], 1e-4, "rel"),
                 row(f"Equity 1y ATM {tag} vega", an["vega"], vb, 1e-4, "rel")]
    S0 = mk.eurusd
    rd, rf = float(mk.usd.zero(T)), float(d.zero(T))
    fxv = mk.fx_vol
    K = I.fx_forward(S0, mk.usd, d, T)
    an = models.bs_greeks(S0, K, rd, rf, fxv, T, True)
    b = models.bump_greeks(lambda x: models.garman_kohlhagen(x, K, rd, rf, fxv, T, True), S0, 1e-3)
    vb = (models.garman_kohlhagen(S0, K, rd, rf, fxv + 1e-4, T, True) - models.garman_kohlhagen(S0, K, rd, rf, fxv - 1e-4, T, True)) / 2e-4
    rows += [row("FX 1y ATM-forward call delta", an["delta"], b["delta"], 1e-4, "rel"),
             row("FX 1y ATM-forward call gamma", an["gamma"], b["gamma"], 1e-4, "rel"),
             row("FX 1y ATM-forward call vega", an["vega"], vb, 1e-4, "rel")]
    # Bachelier swaption on forward rate
    Sw = I.swaption_price(v, 1, 5, 0.0, d, p, mk.norm_vol)[1]
    A = I.swaption_price(v, 1, 5, Sw, d, p, mk.norm_vol)[2]
    Te = year_frac_365(v, add_months(v, 12))
    an = models.bachelier_greeks(Sw, Sw + 0.002, mk.norm_vol, Te, True)
    f = lambda x: models.bachelier(x, Sw + 0.002, mk.norm_vol, Te, True)
    b = models.bump_greeks(f, Sw, abs_bump=1e-5)
    vb = (models.bachelier(Sw, Sw + 0.002, mk.norm_vol + 1e-6, Te, True) - models.bachelier(Sw, Sw + 0.002, mk.norm_vol - 1e-6, Te, True)) / 2e-6
    rows += [row("Swaption 1y5y (Bachelier) delta", an["delta"], b["delta"], 1e-4, "rel"),
             row("Swaption 1y5y (Bachelier) gamma", an["gamma"], b["gamma"], 1e-4, "rel"),
             row("Swaption 1y5y (Bachelier) vega", an["vega"], vb, 1e-4, "rel")]
    # IRS DV01: analytic derivative w.r.t. a parallel zero shift of both curves
    for yrs in (5, 10):
        sw = I.IRS(v, yrs, 0.03, NOTIONAL)
        an = irs_dv01_analytic(sw, d, p)
        up = sw.npv(d.shifted(lambda t: 1e-4), p.shifted(lambda t: 1e-4))
        dn = sw.npv(d.shifted(lambda t: -1e-4), p.shifted(lambda t: -1e-4))
        rows.append(row(f"IRS {yrs}y payer DV01 (per 1bp)", an * 1e-4, (up - dn) / 2, 1e-4, "rel", "analytic derivative vs central bump"))
    return rows


def irs_dv01_analytic(sw, disc, proj):
    """d NPV / d s for a parallel zero-rate shift s of both curves (per unit shift), analytic."""
    v = disc.valuation_date
    fd, fl = sw.fixed_dates(), sw.float_dates()
    tot_f = 0.0
    for a, b in zip(fl[:-1], fl[1:]):
        ta, tb = year_frac_365(v, a), year_frac_365(v, b)
        R = proj.df(ta) / proj.df(tb)
        dfb = disc.df(tb)
        tot_f += ((tb - ta) * R - (R - 1.0) * tb) * dfb
    tot_x = 0.0
    for a, b in zip(fd[:-1], fd[1:]):
        tb = year_frac_365(v, b)
        tot_x += -tb * I.yf_30360(a, b) * disc.df(tb)
    val = sw.notional * (tot_f - sw.fixed_rate * tot_x)
    return val if sw.payer else -val


def convergence(mk, paths=(1_000, 10_000, 100_000, 1_000_000), reps=8):
    """MC standard error vs number of paths: slope of log SE on log N."""
    cx = Ctx(mk)
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    out = []
    for n in paths:
        ses, prices = [], []
        k = 1 if n >= 1_000_000 else reps
        for s in range(k):
            pr, se = models.mc_up_out_call(mk.spx, mk.spx, 1.2 * mk.spx, r, mk.div_yield, mk.vix / 100, T, n, seed=100 + s)
            ses.append(se); prices.append(pr)
        out.append({"paths": n, "se_mean": float(np.mean(ses)), "price_mean": float(np.mean(prices)),
                    "price_sd_across_seeds": float(np.std(prices, ddof=1)) if len(prices) > 1 else None})
    x = np.log([o["paths"] for o in out]); y = np.log([o["se_mean"] for o in out])
    slope = float(np.polyfit(x, y, 1)[0])
    return out, slope


# ------------------------------------------------------------------ Hull-White checks
def hw_setup(mk, steps=96, mc_paths=200_000):
    c = mk.eur.discount
    a, s, mkt, sol = H.calibrate(c, mk.norm_vol)
    hw = H.HW(c, a, s)
    return a, s, mkt, sol, hw


def hw_rows(mk, steps=96, mc_paths=200_000, tree_ref_steps=192):
    a, s, mkt, sol, hw = hw_setup(mk)
    rows, info = [], {"a": a, "sigma": s}
    info["calibration"] = []
    eur = []
    for m in mkt:
        jam = hw.swaption(m["expiry"], m["pay_times"], m["taus"], m["strike"])
        tree = H.tree_price(hw, [m["expiry"]], m["pay_times"], m["taus"], m["strike"], tree_ref_steps)
        info["calibration"].append({"expiry": m["expiry"], "tenor": m["tenor"], "strike": m["strike"], "market_price": m["price"],
                                    "jamshidian_price": jam, "tree_price": tree,
                                    "calibration_error_rel": jam / m["price"] - 1.0})
        rows.append(row(f"HW European {m['expiry']}y{m['tenor']}y: tree vs Jamshidian", tree, jam, 0.005, "rel",
                        f"{tree_ref_steps} steps per year"))
        eur.append(jam)
    m0 = mkt[0]
    ex = [1, 2, 3, 4, 5]
    pt = m0["pay_times"]
    k = m0["strike"]
    tree_b = H.tree_price(hw, ex, pt, np.ones(5), k, tree_ref_steps)
    lsm, se = H.lsmc_price(hw, ex, pt, np.ones(5), k, mc_paths)
    # lower bound: co-terminal Europeans at the SAME strike as the Bermudan
    eur_k = [hw.swaption(m["expiry"], m["pay_times"], m["taus"], k) for m in mkt]
    info.update({"bermudan_tree": tree_b, "bermudan_lsmc": lsm, "bermudan_lsmc_se": se, "bermudan_strike": k,
                 "europeans_at_bermudan_strike": eur_k,
                 "max_european": max(eur_k), "bermudan_over_max_european": tree_b / max(eur_k) - 1.0})
    eur = eur_k
    rr = row("HW Bermudan 1y5y: tree vs Longstaff-Schwartz", lsm, tree_b, 3 * se, "abs", f"LSMC standard error {se:.2e}")
    rr["z"] = (lsm - tree_b) / se
    rows.append(rr)
    rows.append({"check": "HW Bermudan >= max of co-terminal Europeans at the same strike (tree)", "value": tree_b, "reference": max(eur),
                 "difference": tree_b - max(eur), "metric": tree_b - max(eur), "tolerance": 0.0, "tolerance_type": "ge",
                 "passed": bool(tree_b >= max(eur)), "note": ""})
    rows.append({"check": "HW Bermudan >= max of co-terminal Europeans at the same strike (LSMC)", "value": lsm, "reference": max(eur),
                 "difference": lsm - max(eur), "metric": lsm - max(eur), "tolerance": 0.0, "tolerance_type": "ge",
                 "passed": bool(lsm >= max(eur)), "note": ""})
    # QuantLib tree engine on the same curve and parameters
    cx = Ctx(mk)
    qlb = ql_hw_bermudan(mk, cx, a, s, k)
    rows.append(row("HW Bermudan 1y5y: own tree vs QuantLib TreeSwaptionEngine", tree_b * NOTIONAL, qlb, 0.01, "rel",
                    "notional 10m, QuantLib 500 time steps"))
    info["bermudan_quantlib_10m"] = qlb
    info["bermudan_tree_10m"] = tree_b * NOTIONAL
    info["bermudan_lsmc_10m"] = lsm * NOTIONAL
    return rows, info


def ql_hw_bermudan(mk, cx, a, s, strike, steps=500):
    v = cx.v
    cal = ql.NullCalendar()
    idx = ql.IborIndex("E6M", ql.Period(6, ql.Months), 0, ql.EURCurrency(), cal, ql.Unadjusted, False, ql.Actual360(), cx.dh)
    start = Q.qdate(add_months(v, 12))
    end = Q.qdate(add_months(v, 72))
    fs = ql.Schedule(start, end, ql.Period(1, ql.Years), cal, ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Forward, False)
    ls = ql.Schedule(start, end, ql.Period(6, ql.Months), cal, ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Forward, False)
    swap = ql.VanillaSwap(ql.VanillaSwap.Payer, NOTIONAL, fs, strike, ql.Thirty360(ql.Thirty360.BondBasis), ls, idx, 0.0, ql.Actual360())
    ex = ql.BermudanExercise([Q.qdate(add_months(v, 12 * k)) for k in range(1, 6)])
    sw = ql.Swaption(swap, ex)
    model = ql.HullWhite(cx.dh, a, s)
    sw.setPricingEngine(ql.TreeSwaptionEngine(model, steps))
    return sw.NPV()


def hw_convergence(mk, a, s, steps=(3, 6, 12, 24, 48, 96, 192)):
    c = mk.eur.discount
    hw = H.HW(c, a, s)
    m = H.market_cosetup(c, mk.norm_vol)[0]
    jam = hw.swaption(m["expiry"], m["pay_times"], m["taus"], m["strike"])
    out = []
    for n in steps:
        eu = H.tree_price(hw, [1], m["pay_times"], m["taus"], m["strike"], n)
        be = H.tree_price(hw, [1, 2, 3, 4, 5], m["pay_times"], np.ones(5), m["strike"], n)
        out.append({"steps_per_year": n, "european_tree": eu, "european_jamshidian": jam, "european_rel_error": eu / jam - 1,
                    "bermudan_tree": be})
    return out


# ------------------------------------------------------------------ stress
def stress_rows(mk):
    cx = Ctx(mk)
    v, d, p = cx.v, cx.d, cx.p
    rows = []

    def st(name, new, base, direction):
        ok = bool(np.isfinite(new) and ((new > base) if direction == "up" else (new < base)))
        rows.append({"check": name, "value": float(new), "reference": float(base), "difference": float(new - base),
                     "metric": float(new - base), "tolerance": 0.0, "tolerance_type": f"direction {direction}", "passed": ok, "note": ""})

    S = I.swaption_price(v, 1, 5, 0.0, d, p, mk.norm_vol)[1]
    base = I.swaption_price(v, 1, 5, S, d, p, mk.norm_vol)[0]
    for f in (0.5, 2.0):
        new = I.swaption_price(v, 1, 5, S, d, p, mk.norm_vol * f)[0]
        st(f"Payer swaption 1y5y ATM, normal vol x{f}", new, base, "up" if f > 1 else "down")
    atm = I.cap_atm_strike(v, 5, d, p)
    bc = I.cap_floor_price(v, 5, atm, d, p, mk.norm_vol)
    for f in (0.5, 2.0):
        st(f"Cap 5y ATM, normal vol x{f}", I.cap_floor_price(v, 5, atm, d, p, mk.norm_vol * f), bc, "up" if f > 1 else "down")
    for shift in (-0.02, 0.02):
        ds, ps = d.shifted(lambda t, s=shift: s), p.shifted(lambda t, s=shift: s)
        tag = f"curves {shift * 1e4:+.0f}bp"
        st(f"Payer IRS 10y NPV, {tag}", I.IRS(v, 10, 0.03, NOTIONAL).npv(ds, ps), I.IRS(v, 10, 0.03, NOTIONAL).npv(d, p), "up" if shift > 0 else "down")
        st(f"Payer swaption 1y5y strike fixed, {tag}", I.swaption_price(v, 1, 5, S, ds, ps, mk.norm_vol)[0], base, "up" if shift > 0 else "down")
        st(f"Cap 5y ATM strike fixed, {tag}", I.cap_floor_price(v, 5, atm, ds, ps, mk.norm_vol), bc, "up" if shift > 0 else "down")
        T1 = year_frac_365(v, add_months(v, 12))
        F0 = I.fx_forward(mk.eurusd, mk.usd, d, T1)
        F1 = I.fx_forward(mk.eurusd, mk.usd, ds, T1)
        c0 = models.garman_kohlhagen(mk.eurusd, F0, float(mk.usd.zero(T1)), float(d.zero(T1)), mk.fx_vol, T1, True)
        c1 = models.garman_kohlhagen(mk.eurusd, F0, float(mk.usd.zero(T1)), float(ds.zero(T1)), mk.fx_vol, T1, True)
        st(f"EUR call 1y strike fixed, EUR curve {shift * 1e4:+.0f}bp", c1, c0, "down" if shift > 0 else "up")
    mat, T = cx.T_of(12)
    r = float(mk.usd.zero(T))
    p0 = models.black_scholes(mk.spx, mk.spx, r, mk.div_yield, mk.vix / 100, T, False)
    for f in (0.5, 2.0):
        st(f"S&P 500 put 1y ATM, vol x{f}", models.black_scholes(mk.spx, mk.spx, r, mk.div_yield, mk.vix / 100 * f, T, False), p0,
           "up" if f > 1 else "down")
    # Hull-White: sigma and a
    a, s, mkt, sol, hw = hw_setup(mk)
    m0 = mkt[0]
    ex = [1, 2, 3, 4, 5]
    base_b = H.tree_price(hw, ex, m0["pay_times"], np.ones(5), m0["strike"], 48)
    for f in (0.5, 2.0):
        b = H.tree_price(H.HW(mk.eur.discount, a, s * f), ex, m0["pay_times"], np.ones(5), m0["strike"], 48)
        st(f"HW Bermudan 1y5y, sigma x{f}", b, base_b, "up" if f > 1 else "down")
    b_small = H.tree_price(H.HW(mk.eur.discount, 1e-4, s), ex, m0["pay_times"], np.ones(5), m0["strike"], 48)
    b_big = H.tree_price(H.HW(mk.eur.discount, 0.2, s), ex, m0["pay_times"], np.ones(5), m0["strike"], 48)
    st("HW Bermudan 1y5y, a=1e-4 above a=0.2 (sigma fixed)", b_small, b_big, "up")
    rows.append({"check": "HW Bermudan prices finite for a=1e-4 and a=0.2", "value": b_small, "reference": b_big, "difference": b_small - b_big,
                 "metric": 0.0, "tolerance": 0.0, "tolerance_type": "finite", "passed": bool(np.isfinite(b_small) and np.isfinite(b_big) and b_small > 0 and b_big > 0), "note": ""})
    return rows
