from _common import *
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dvv import market, risk, greeks as G, data, curves as C

mk = market.load_market()
e = mk.eur
yc = data.load_ecb_yc(); fx = data.load_simple("eurusd.csv"); sp = data.load_simple("sp500.csv"); vx = data.load_simple("vix.csv")
h = risk.history(yc, fx, sp, vx)
dn, lr = risk.scenario_factors(h)
fvol = risk.realised_vol_series(fx).reindex(h.index)
pf = risk.Portfolio(mk.valuation_date, mk.usd, e.on_shift, e.basis_zero)
WINDOW = 250
N = len(h)
res = {"history_start": str(h.index[0].date()), "history_end": str(h.index[-1].date()), "n_days": N, "window": WINDOW}

# ----- valuation date report
i = N - 1
row = h.iloc[i]
params = row[C.SVENSSON].values.astype(float)
pf.set_units(row["fx"], row["spx"])
k = pf.strikes(params, row["fx"], row["spx"])
vol_i = float(fvol.iloc[i])
parts = pf.value(params, np.zeros((1, 11)), row["fx"], row["spx"], row["vix"], vol_i, k, parts=True)[:, 0]
dv = G.full_report(pf, params, row["fx"], row["spx"], row["vix"], vol_i, k)
pnl_now, base_now, _ = risk.pnl_scenarios(pf, h, i, WINDOW, dn, lr, vol_i)
var99, es975 = risk.var_es(pnl_now)
res["valuation"] = {"date": str(h.index[i].date()), "strikes": k, "position_values_eur": dict(zip(G.NAMES, parts)),
                    "portfolio_value_eur": float(parts.sum()), "fx_vol": vol_i,
                    "dv01_parallel_eur_per_bp": dict(zip(G.NAMES, dv["parallel_dv01"])),
                    "dv01_parallel_total": float(dv["parallel_dv01"].sum()),
                    "key_rate_dv01_total": dict(zip(map(str, risk.KR_T.astype(int)), dv["key_rate_dv01"].sum(1))),
                    "key_rate_dv01_by_position": {str(int(t)): dict(zip(G.NAMES, dv["key_rate_dv01"][j])) for j, t in enumerate(risk.KR_T)},
                    "key_rate_sum_total": float(dv["key_rate_dv01"].sum()),
                    "var99_1d_eur": var99, "es975_1d_eur": es975}

# ----- backtest
rows = []
for i in range(WINDOW, N - 1):
    r = h.iloc[i]
    p_i = r[C.SVENSSON].values.astype(float)
    pnl, base, k_i = risk.pnl_scenarios(pf, h, i, WINDOW, dn, lr, float(fvol.iloc[i]))
    r1 = h.iloc[i + 1]
    p_1 = r1[C.SVENSSON].values.astype(float)
    nxt = pf.value(p_1, np.zeros((1, 11)), r1["fx"], r1["spx"], r1["vix"], float(fvol.iloc[i]), k_i)[0]
    v99, es = risk.var_es(pnl)
    rows.append({"date": h.index[i + 1], "var99": v99, "es975": es, "pnl": nxt - base})
bt = pd.DataFrame(rows).set_index("date")
bt["exception"] = (-bt["pnl"] > bt["var99"]).astype(int)
bt.to_csv(RES / "var_backtest.csv")
n = len(bt); x = int(bt["exception"].sum())
lk, pk = risk.kupiec(x, n, 0.01)
lc, pc = risk.christoffersen_ind(bt["exception"].values)
exc_losses = -bt.loc[bt.exception == 1, "pnl"]
res["backtest"] = {"n_days": n, "start": str(bt.index[0].date()), "end": str(bt.index[-1].date()),
                   "exceptions": x, "expected_exceptions": 0.01 * n, "exception_rate": x / n,
                   "kupiec_lr": lk, "kupiec_p": pk, "christoffersen_lr": lc, "christoffersen_p": pc,
                   "mean_var99": float(bt.var99.mean()), "mean_es975": float(bt.es975.mean()),
                   "mean_loss_on_exception_days": float(exc_losses.mean()) if x else None,
                   "mean_var99_on_exception_days": float(bt.loc[bt.exception == 1, "var99"].mean()) if x else None}

# ----- P&L explain on 10 random days
rng = np.random.default_rng(42)
days = sorted(rng.choice(np.arange(WINDOW, N - 1), 10, replace=False))
expl = []
for i in days:
    r = h.iloc[i]
    p_i = r[C.SVENSSON].values.astype(float)
    pf.set_units(r["fx"], r["spx"])
    k_i = pf.strikes(p_i, r["fx"], r["spx"])
    vol_i = float(fvol.iloc[i])
    delta, gamma, base = G.factor_sensitivities(pf, p_i, r["fx"], r["spx"], r["vix"], vol_i, k_i)
    nd = h.index[i + 1]
    dxn = dn.loc[nd].values
    dxl = lr.loc[nd][["fx", "spx", "vix"]].values
    dx = np.concatenate([dxn, dxl])
    full = pf.value(p_i, dxn[None, :], r["fx"] * np.exp(dxl[0]), r["spx"] * np.exp(dxl[1]), r["vix"] * np.exp(dxl[2]), vol_i, k_i)[0] - base
    dg = G.delta_gamma_pnl(delta, gamma, dx)
    linear = float(delta @ dx)
    expl.append({"date": str(nd.date()), "full_revaluation": float(full), "delta_gamma": dg, "delta_only": linear,
                 "residual": float(full - dg), "residual_pct_of_abs_full": float(abs(full - dg) / abs(full)) if abs(full) > 1e-9 else None})
res["pnl_explain"] = expl
res["pnl_explain_max_abs_residual"] = float(max(abs(x["residual"]) for x in expl))
res["pnl_explain_median_abs_full"] = float(np.median([abs(x["full_revaluation"]) for x in expl]))
save("risk.json", res)

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(bt.index, -bt.var99 / 1e3, color="C3", lw=0.8, label="-VaR 99% (1 day)")
ax[0].plot(bt.index, bt.pnl / 1e3, color="C0", lw=0.5, label="actual P&L")
ex = bt[bt.exception == 1]
ax[0].scatter(ex.index, ex.pnl / 1e3, color="k", s=14, zorder=3, label=f"exceptions ({x})")
ax[0].set_ylabel("kEUR"); ax[0].legend(loc="lower left"); ax[0].set_title("Historical-simulation VaR backtest (constant-maturity portfolio)")
ax[1].plot(bt.index, bt.var99 / 1e3, color="C3", lw=0.8, label="VaR 99%"); ax[1].plot(bt.index, bt.es975 / 1e3, color="C1", lw=0.8, label="ES 97.5%")
ax[1].set_ylabel("kEUR"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "var_backtest.png", dpi=130)
print(json.dumps({k: v for k, v in res.items() if k not in ("pnl_explain",)}, indent=1, default=float))
for x_ in expl: print(x_)
