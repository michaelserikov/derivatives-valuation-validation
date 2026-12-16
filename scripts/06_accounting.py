from _common import *
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dvv import market, data, hedge_acc as HA, hullwhite as H, xva, instruments as I, models

mk = market.load_market()
val = load("validation.json")
a, s = val["hull_white_info"]["a"], val["hull_white_info"]["sigma"]
d, p, v = mk.eur.discount, mk.eur.projection, mk.valuation_date
N = 10_000_000.0

# ---------------- 5a CVA / DVA of the 10y payer IRS (fixed 3%)
hw = H.HW(d, a, s)
sw = I.IRS(v, 10, 0.03, 1.0)
npv_unit = sw.npv(d, p)
pt, taus = xva.swap_terms(10)
keff = xva.effective_strike(hw, pt, taus, 0.03, npv_unit)
ts, EE, ENE, EEd, ENEd, M, MSE = xva.simulate_exposure(hw, 10, keff, n_paths=5000, return_se=True)
cva = xva.cva_from_discounted_ee(ts, EEd, mk.haz_cpty, mk.recovery)
dva = xva.cva_from_discounted_ee(ts, ENEd, mk.haz_own, mk.recovery)
strip = xva.swaption_strip_ee(hw, ts, 10, keff, True)
strip_r = xva.swaption_strip_ee(hw, ts, 10, keff, False)
cva_strip = xva.cva_from_discounted_ee(ts, strip, mk.haz_cpty, mk.recovery)
dva_strip = xva.cva_from_discounted_ee(ts, strip_r, mk.haz_own, mk.recovery)
# second, market-style strip: forward-starting swaptions at the flat 80bp normal vol (single-curve forward swap rates)
bach = []
for t in ts:
    rem = pt[pt > t + 1e-9]
    if len(rem) == 0:
        bach.append(0.0); continue
    tau = taus[-len(rem):]
    Sf, A = H.single_curve_forward_swap(d, float(t), rem, tau)
    bach.append(models.bachelier(Sf, keff, mk.norm_vol, max(t, 0.0) * H.K365, True, A) if t > 0 else max(1 - hw.P0(rem[-1]) - keff * A, 0))
cva_bach = xva.cva_from_discounted_ee(ts, np.array(bach), mk.haz_cpty, mk.recovery)
se_ee0 = 0.0
expected_mean = np.array([hw.P0(t) - hw.P0(10.0) - keff * sum(hw.P0(x) for x in pt if x > t + 1e-9) for t in ts])
res = {"notional": N, "fixed_rate": 0.03, "npv": npv_unit * N, "effective_strike": keff, "hw_a": a, "hw_sigma": s,
       "hazard_cpty": mk.haz_cpty, "hazard_own": mk.haz_own, "recovery": mk.recovery, "paths": 5000,
       "ee0": float(EE[0] * N), "max_npv_0": max(npv_unit, 0.0) * N,
       "cva": cva * N, "dva": dva * N, "cva_swaption_strip_jamshidian": cva_strip * N, "dva_swaption_strip_jamshidian": dva_strip * N,
       "cva_swaption_strip_bachelier_80bp": cva_bach * N,
       "cva_mc_vs_strip_rel": cva / cva_strip - 1.0, "dva_mc_vs_strip_rel": dva / dva_strip - 1.0,
       "cva_mc_vs_bachelier_strip_rel": cva / cva_bach - 1.0,
       "mean_discounted_value_max_abs_error": float(np.abs(M - expected_mean).max() * N),
       "mean_discounted_value_max_z": float((np.abs(M - expected_mean)[MSE > 0] / MSE[MSE > 0]).max()),
       "mean_discounted_value_scale": float(np.abs(expected_mean).max() * N),
       "peak_ee": float(EE.max() * N), "peak_ee_time_years": float(ts[EE.argmax()]),
       "peak_ene": float(ENE.max() * N), "peak_ene_time_years": float(ts[ENE.argmax()])}
# simulation error of EE_d by seeds
cvas = []
for sd in range(10):
    _, _, _, e2, _, _ = xva.simulate_exposure(hw, 10, keff, n_paths=5000, seed=100 + sd)
    cvas.append(xva.cva_from_discounted_ee(ts, e2, mk.haz_cpty, mk.recovery) * N)
res["cva_mc_se_over_10_seeds"] = float(np.std(cvas, ddof=1))
res["cva_mc_mean_over_10_seeds"] = float(np.mean(cvas))
pd.DataFrame({"t": ts, "EE": EE * N, "ENE": ENE * N, "EE_discounted": EEd * N, "ENE_discounted": ENEd * N,
              "EE_swaption_strip": strip * N}).to_csv(RES / "exposure_profile.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(ts, EE * N / 1e3, label="EE (positive)"); ax.plot(ts, -ENE * N / 1e3, label="ENE (negative)")
ax.plot(ts, strip * N / 1e3, "--", color="k", lw=0.8, label="swaption strip (discounted EE)")
ax.plot(ts, EEd * N / 1e3, ":", label="discounted EE (MC)")
ax.set_xlabel("years"); ax.set_ylabel("kEUR"); ax.set_title("10y payer IRS: Hull-White exposure profile"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "exposure.png", dpi=130)
save("xva.json", res)

# ---------------- 5b hedge accounting
yc = data.load_ecb_yc(); estr = data.load_simple("estr.csv"); e6 = data.load_simple("euribor6m.csv")
df, meta = HA.run(yc, estr, e6, a, s, mk.haz_cpty, mk.haz_own, mk.recovery, paths=5000)
df.to_csv(RES / "hedge_accounting.csv", index=False)
last = df.iloc[-1]
meta.update({"designation": str(HA.DESIGNATION), "notional": HA.NOTIONAL, "final_cum_swap": float(last.cum_S), "final_cum_hyp": float(last.cum_H),
             "final_dollar_offset_cum": float(last.dollar_offset_cum), "final_oci_cum": float(last.oci_cum),
             "final_pnl_ineffective_cum": float(last.pnl_ineffective_cum),
             "max_pnl_ineffective_cum": float(df.pnl_ineffective_cum.abs().max()),
             "period_dollar_offset_min": float(df.dollar_offset_period.min()), "period_dollar_offset_max": float(df.dollar_offset_period.max()),
             "max_credit_adj": float(df.credit_adj.max()), "max_abs_credit_adj_effect_cum": float(df.pnl_credit_adj_cum.abs().max()),
             "peak_fv_swap": float(df.FV_swap.max())})
save("hedge_accounting.json", meta)
save("fair_value_hierarchy.json", [{"instrument": a_, "level": b_, "reason": c_} for a_, b_, c_ in HA.FAIR_VALUE_HIERARCHY])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
dd = pd.to_datetime(df.date)
ax[0].plot(dd, df.cum_S / 1e3, label="swap (cum. change incl. settlements)"); ax[0].plot(dd, df.cum_H / 1e3, "--", label="hypothetical derivative")
ax[0].set_ylabel("kEUR"); ax[0].legend(fontsize=8); ax[0].set_title("Cash flow hedge: cumulative changes")
ax[1].scatter(df.dH / 1e3, df.dS / 1e3); lim = [df.dH.min() / 1e3, df.dH.max() / 1e3]
ax[1].plot(lim, lim, "k--", lw=0.6); ax[1].set_xlabel("hypothetical derivative, quarterly change (kEUR)"); ax[1].set_ylabel("swap (kEUR)")
ax[1].set_title(f"Regression: slope {meta['regression_slope']:.4f}, R2 {meta['regression_r2']:.5f}")
fig.tight_layout(); fig.savefig(FIG / "hedge_accounting.png", dpi=130)
print(json.dumps(res, indent=1)); print(json.dumps(meta, indent=1))
