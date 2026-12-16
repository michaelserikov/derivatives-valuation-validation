import numpy as np, json, pathlib
import pytest
from dvv import xva, hullwhite as H, instruments as I, models, data, hedge_acc as HA, validation as V

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def xv(mk):
    a, s, mkt, sol, hw = V.hw_setup(mk)
    d, p, v = mk.eur.discount, mk.eur.projection, mk.valuation_date
    npv = I.IRS(v, 10, 0.03, 1.0).npv(d, p)
    pt, taus = xva.swap_terms(10)
    keff = xva.effective_strike(hw, pt, taus, 0.03, npv)
    out = xva.simulate_exposure(hw, 10, keff, n_paths=20_000, return_se=True)
    return hw, npv, keff, pt, taus, out


def test_ee_at_zero_equals_positive_npv(xv):
    hw, npv, keff, pt, taus, (ts, EE, ENE, EEd, ENEd, M, SE) = xv
    assert abs(EE[0] - max(npv, 0.0)) < 1e-12


def test_mean_discounted_value_matches_forward_value_within_mc_error(xv):
    hw, npv, keff, pt, taus, (ts, EE, ENE, EEd, ENEd, M, SE) = xv
    exp = np.array([hw.P0(t) - hw.P0(10.0) - keff * sum(hw.P0(x) for x in pt if x > t + 1e-9) for t in ts])
    ok = SE > 0
    assert np.max(np.abs(M - exp)[ok] / SE[ok]) < 4.5


def test_cva_vs_bachelier_swaption_strip_within_10pct(mk, xv):
    hw, npv, keff, pt, taus, (ts, EE, ENE, EEd, ENEd, M, SE) = xv
    bach = []
    for t in ts:
        rem = pt[pt > t + 1e-9]
        if len(rem) == 0:
            bach.append(0.0); continue
        Sf, A = H.single_curve_forward_swap(mk.eur.discount, float(t), rem, taus[-len(rem):])
        bach.append(models.bachelier(Sf, keff, mk.norm_vol, t * H.K365, True, A) if t > 0 else max(1 - hw.P0(rem[-1]) - keff * A, 0))
    cva = xva.cva_from_discounted_ee(ts, EEd, 0.01, 0.4)
    strip = xva.cva_from_discounted_ee(ts, np.array(bach), 0.01, 0.4)
    assert abs(cva / strip - 1) < 0.10


def test_cva_dva_positive_and_dva_smaller(xv):
    hw, npv, keff, pt, taus, (ts, EE, ENE, EEd, ENEd, M, SE) = xv
    cva = xva.cva_from_discounted_ee(ts, EEd, 0.01, 0.4)
    dva = xva.cva_from_discounted_ee(ts, ENEd, 0.006, 0.4)
    assert cva > 0 and dva > 0 and dva < cva


def test_cva_zero_for_zero_hazard_or_full_recovery(xv):
    hw, npv, keff, pt, taus, (ts, EE, ENE, EEd, ENEd, M, SE) = xv
    assert xva.cva_from_discounted_ee(ts, EEd, 0.0, 0.4) == 0.0
    assert abs(xva.cva_from_discounted_ee(ts, EEd, 0.01, 1.0)) < 1e-15


def test_hedge_accounting_results():
    res = json.loads((RES / "hedge_accounting.json").read_text())
    assert res["n_quarters"] == 20
    assert abs(res["regression_slope"] - 1) < 0.01 and res["regression_r2"] > 0.999
    assert res["max_pnl_ineffective_cum"] < 0.01 * res["peak_fv_swap"]


def test_hedge_rerun_matches_saved(mk):
    a, s = 0.0194, 0.00825
    yc = data.load_ecb_yc(); estr = data.load_simple("estr.csv"); e6 = data.load_simple("euribor6m.csv")
    df, meta = HA.run(yc, estr, e6, a, s, paths=1000)
    saved = json.loads((RES / "hedge_accounting.json").read_text())
    assert abs(meta["fixed_rate_hyp"] - saved["fixed_rate_hyp"]) < 1e-12
    assert abs(df["FV_hyp"].iloc[0] - 67160.7) < 1.0


def test_hypothetical_derivative_zero_at_inception():
    yc = data.load_ecb_yc(); estr = data.load_simple("estr.csv"); e6 = data.load_simple("euribor6m.csv")
    df, meta = HA.run(yc, estr, e6, 0.0194, 0.00825, paths=500)
    d0, cur0 = HA.snapshot(HA.DESIGNATION, yc, estr, e6)
    hyp = I.IRS(HA.DESIGNATION, 5, meta["fixed_rate_hyp"], HA.NOTIONAL)
    assert abs(HA.value_swap(hyp, d0, cur0, lambda x: 0.0)) < 1e-4


def test_fair_value_hierarchy_covers_all_instruments():
    names = " ".join(x[0] for x in HA.FAIR_VALUE_HIERARCHY)
    for w in ("IRS", "swaption", "Bermudan", "FX", "S&P", "barrier", "CVA"):
        assert w in names
