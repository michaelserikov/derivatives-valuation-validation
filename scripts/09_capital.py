"""v0.2: FRTB sensitivities-based method, supervisory outlier test and a small internal capital view."""
from _common import *
import dataclasses
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dvv import market, risk, data, frtb, bankbook as bb, curves as C

mk = market.load_market(); e = mk.eur; cur = e.discount
old = load("risk.json")
# ---------------- A: FRTB SBM
pf = frtb.RegPortfolio(mk.valuation_date, mk.usd, e.on_shift, e.basis_zero).freeze(e.params, mk.eurusd, mk.spx, mk.vix, mk.fx_vol)
A = frtb.sbm(pf)
s = frtb.sensitivities(pf)
A["standalone"] = {n: frtb.sbm(pf, np.eye(4)[i])["sbm"] for i, n in enumerate(["swap", "swaption", "fx call", "index put"])}
A["one_day_var99"] = old["valuation"]["var99_1d_eur"]; A["one_day_es975"] = old["valuation"]["es975_1d_eur"]
A["es975_10d_scaled"] = A["one_day_es975"] * np.sqrt(10)
A["parallel_dv01_check"] = {"frtb_nodes": float(s["eur"].sum() * 1e-4), "risk_report": old["valuation"]["dv01_parallel_total"]}

# ---------------- B: outlier test
b0 = bb.Book()
B = {"base": bb.outlier(cur, b0), "parts_parallel_up": bb.eve_change(cur, b0, "parallel up", parts=True)}
def worst(b): 
    o = bb.outlier(cur, b); return o["worst_eve_pct_tier1"], o["worst_nii_pct_tier1"]
grid = np.arange(0, 801, 10.0)
hed = pd.DataFrame([(n, *worst(dataclasses.replace(b0, swap=n))) for n in grid], columns=["swap", "eve", "nii"])
hed.to_csv(RES / "irrbb_hedge.csv", index=False)
ok = hed[(hed.eve >= -15) & (hed.nii >= -5)]
B["hedge_range_both_limits"] = [float(ok.swap.min()), float(ok.swap.max())] if len(ok) else None
best = float(hed.loc[hed.eve.idxmax(), "swap"]); B["hedge_best_eve"] = {"swap": best, "eve": float(hed.eve.max()), "nii": float(hed.nii[hed.eve.idxmax()])}
rows = []
for core in (0.4, 0.6, 0.8):
    for yrs in (4, 8, 12):
        for h in (0.0, best):
            b = dataclasses.replace(b0, core=core, core_years=yrs, swap=h); w = worst(b)
            rows.append(dict(core=core, average_life=(yrs + 1) / 2, swap=h, eve=w[0], nii=w[1]))
beh = pd.DataFrame(rows); beh.to_csv(RES / "irrbb_deposit_behaviour.csv", index=False)
B["behaviour"] = rows
rows = []
for up, dn in ((1.0, 1.0), (0.8, 1.2), (0.5, 2.0)):
    b = dataclasses.replace(b0, cpr_mult={"up": up, "down": dn}); o = bb.outlier(cur, b)
    rows.append(dict(up=up, down=dn, eve_up=o["eve"]["parallel up"], eve_down=o["eve"]["parallel down"], worst=o["worst_eve_pct_tier1"]))
B["prepayment"] = rows

# ---------------- C: internal capital view (one year, 99.9%)
seg = [(500.0, 0.015, 0.45, 0.20, 100), (900.0, 0.006, 0.20, 0.15, 4500)]
asrf = sum(bb.asrf_ec(*x[:4]) for x in seg)
el = sum(x[0] * x[1] * x[2] for x in seg)
L = bb.simulate_loss(seg); fine = bb.simulate_loss([(*x[:4], 10 ** 6) for x in seg], seed=6)
q = lambda x: float(np.quantile(x, 0.999) - el)
yc = data.load_ecb_yc(); cols = list(C.SR_NODES); T = np.array(list(C.SR_NODES.values()), float)
d1 = yc[cols].diff().dropna().values / 100
def eve_nodes(sh, b):
    """EVE change for node shifts of the curve (full revaluation, no floor, base prepayment)."""
    c1 = cur.shifted(lambda t: np.interp(t, T, sh)); v = lambda x: bb.bullet_value(cur, c1, x) - 1
    lad = lambda n: np.mean([v(float(i)) for i in range(1, n + 1)])
    return (b.float_loans * v(.25) + b.mortgages * (bb.mortgage_value(cur, c1, b, None) - 1) + b.bonds * lad(9) - b.sight * b.core * lad(b.core_years)
            - b.term * np.mean([v(x) for x in np.arange(.25, 2.01, .25)]) - b.covered * lad(7) + b.swap * (v(.5) - v(float(b.swap_years))))
def ec_rates(b):
    g = np.array([eve_nodes(np.eye(len(T))[j] * 1e-4, b) / 1e-4 for j in range(len(T))])
    normal = float(np.sqrt(g @ np.cov(d1.T) @ g * 250) * 3.0902)
    y = yc[cols].values[::5] / 100; ann = y[50:] - y[:-50]
    pl = np.array([eve_nodes(a, b) for a in ann])
    return normal, float(-pl.min())
trading = A["one_day_var99"] / 1e6 * np.sqrt(250) * 3.0902 / 2.3263
C_ = {"expected_loss": el, "credit_asrf": asrf, "credit_simulated": q(L), "credit_simulated_granular": q(fine), "trading": trading}
for lab, b in (("unhedged", b0), ("hedged", dataclasses.replace(b0, swap=best))):
    nrm, hist = ec_rates(b); ec = [q(L), nrm, trading]
    C_[lab] = {"rates_normal": nrm, "rates_worst_year_2016_2026": hist, "sum": sum(ec), "rho_0.5": bb.aggregate(ec, .5), "rho_0": bb.aggregate(ec, 0.0),
               "use_of_tier1_pct": {"sum": 100 * sum(ec) / 150, "rho_0.5": 100 * bb.aggregate(ec, .5) / 150, "rho_0": 100 * bb.aggregate(ec, 0.0) / 150}}
    st = -bb.eve_change(cur, b, "parallel up")
    C_[lab]["stress_rates_up_and_pd_x3"] = {"eve_loss": st, "credit_loss": sum(x[0] * min(3 * x[1], 1) * x[2] for x in seg), "tier1_left": 150 - st - sum(x[0] * 3 * x[1] * x[2] for x in seg)}
save("capital.json", {"frtb": A, "irrbb": B, "icaap": C_})

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
o = B["base"]["eve"]; h = bb.outlier(cur, dataclasses.replace(b0, swap=best))["eve"]; x = np.arange(6)
ax[0].bar(x - .2, [o[k] / 1.5 for k in bb.SCEN], .4, label="without swap", color="#8a5a44"); ax[0].bar(x + .2, [h[k] / 1.5 for k in bb.SCEN], .4, label=f"payer swap {best:.0f} m EUR", color="#2f6690")
ax[0].axhline(-15, color="k", ls="--", lw=.8); ax[0].axhline(0, color="k", lw=.6); ax[0].set_xticks(x, [k.replace(" ", "\n") for k in bb.SCEN], fontsize=8)
ax[0].set_ylabel("change of EVE, % of Tier 1"); ax[0].legend(fontsize=8, frameon=False); ax[0].set_title("Six supervisory shocks", fontsize=10)
ax[1].plot(hed.swap, hed.eve, color="#2f6690", label="worst EVE change (limit -15%)"); ax[1].plot(hed.swap, hed.nii, color="#c8553d", label="worst NII change (limit -5%)")
ax[1].axhline(-15, color="#2f6690", ls="--", lw=.8); ax[1].axhline(-5, color="#c8553d", ls="--", lw=.8)
ax[1].set_xlabel("payer swap, m EUR"); ax[1].set_ylabel("% of Tier 1"); ax[1].legend(fontsize=8, frameon=False); ax[1].set_title("What the hedge costs in income", fontsize=10)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "irrbb.png", dpi=140)
print(json.dumps({"frtb": A, "irrbb": {k: v for k, v in B.items()}, "icaap": C_}, indent=1, default=float))
