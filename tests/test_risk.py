import numpy as np, json, pathlib
import pandas as pd
import pytest
from dvv import risk, greeks as G, data, curves as C, instruments as I, models

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def setup(mk):
    yc = data.load_ecb_yc(); fx = data.load_simple("eurusd.csv"); sp = data.load_simple("sp500.csv"); vx = data.load_simple("vix.csv")
    h = risk.history(yc, fx, sp, vx)
    dn, lr = risk.scenario_factors(h)
    fv = risk.realised_vol_series(fx).reindex(h.index)
    pf = risk.Portfolio(mk.valuation_date, mk.usd, mk.eur.on_shift, mk.eur.basis_zero)
    return h, dn, lr, fv, pf


def test_key_rate_dv01_sums_to_parallel(mk, setup):
    h, dn, lr, fv, pf = setup
    row = h.iloc[-1]
    params = row[C.SVENSSON].values.astype(float)
    pf.set_units(row["fx"], row["spx"])
    k = pf.strikes(params, row["fx"], row["spx"])
    rep = G.full_report(pf, params, row["fx"], row["spx"], row["vix"], float(fv.iloc[-1]), k)
    assert abs(rep["key_rate_dv01"].sum() / rep["parallel_dv01"].sum() - 1) < 1e-4


def test_portfolio_matches_instrument_pricers(mk, setup):
    h, dn, lr, fv, pf = setup
    row = h.iloc[-1]
    params = row[C.SVENSSON].values.astype(float)
    pf.set_units(row["fx"], row["spx"])
    k = pf.strikes(params, row["fx"], row["spx"])
    vol = float(fv.iloc[-1])
    parts = pf.value(params, np.zeros((1, 11)), row["fx"], row["spx"], row["vix"], vol, k, parts=True)[:, 0]
    d, p, v = mk.eur.discount, mk.eur.projection, mk.valuation_date
    assert abs(parts[0]) < 1e-4
    assert abs(parts[1] + I.swaption_price(v, 1, 5, k["swpt"], d, p, 0.008, True, 1e7)[0]) < 1e-3
    T = pf.T1
    c = models.garman_kohlhagen(row["fx"], k["fx"], float(mk.usd.zero(T)), float(d.zero(T)), vol, T, True) * 1e7 / row["fx"]
    assert abs(parts[2] - c) < 1e-3
    assert parts[3] > 0 and parts[2] > 0


def test_var_es_known_sample():
    pnl = -np.arange(1, 1001, dtype=float)
    v, e = risk.var_es(pnl)
    assert abs(v - np.quantile(np.arange(1, 1001), 0.99)) < 1e-9
    assert abs(e - 988.0) < 1e-9  # mean of losses 976..1000 (97.5% ES); ES(97.5%) can lie below VaR(99%)


def test_kupiec_exact_expected_count_gives_zero_lr():
    lr, p = risk.kupiec(10, 1000, 0.01)
    assert lr < 1e-9 and p > 0.99
    lr2, p2 = risk.kupiec(30, 1000, 0.01)
    assert p2 < 0.001


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(0)
    iid = (rng.random(5000) < 0.02).astype(int)
    assert risk.christoffersen_ind(iid)[1] > 0.01
    clustered = np.zeros(5000, dtype=int)
    for s in range(100, 5000, 250):
        clustered[s:s + 5] = 1
    assert risk.christoffersen_ind(clustered)[1] < 0.001


def test_delta_gamma_explains_pnl(mk, setup):
    h, dn, lr, fv, pf = setup
    i = 1800
    r = h.iloc[i]
    p_i = r[C.SVENSSON].values.astype(float)
    pf.set_units(r["fx"], r["spx"])
    k = pf.strikes(p_i, r["fx"], r["spx"])
    vol = float(fv.iloc[i])
    delta, gamma, base = G.factor_sensitivities(pf, p_i, r["fx"], r["spx"], r["vix"], vol, k)
    nd = h.index[i + 1]
    dxn = dn.loc[nd].values
    dxl = lr.loc[nd][["fx", "spx", "vix"]].values
    full = pf.value(p_i, dxn[None, :], r["fx"] * np.exp(dxl[0]), r["spx"] * np.exp(dxl[1]), r["vix"] * np.exp(dxl[2]), vol, k)[0] - base
    dg = G.delta_gamma_pnl(delta, gamma, np.concatenate([dxn, dxl]))
    assert abs(full - dg) < 0.1 * max(abs(full), 1e4)


def test_backtest_results_consistent_with_csv():
    res = json.loads((RES / "risk.json").read_text())
    bt = pd.read_csv(RES / "var_backtest.csv")
    assert int(bt["exception"].sum()) == res["backtest"]["exceptions"]
    assert len(bt) == res["backtest"]["n_days"]
    assert ((-bt["pnl"] > bt["var99"]).astype(int) == bt["exception"]).all()
    assert len(res["pnl_explain"]) == 10
