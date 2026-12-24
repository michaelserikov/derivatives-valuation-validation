import dataclasses
import numpy as np
import pytest
from scipy.stats import norm
from dvv import frtb, bankbook as bb


@pytest.fixture(scope="module")
def pf(mk):
    e = mk.eur
    return frtb.RegPortfolio(mk.valuation_date, mk.usd, e.on_shift, e.basis_zero).freeze(e.params, mk.eurusd, mk.spx, mk.vix, mk.fx_vol)


def test_tenor_correlations_match_the_published_table():
    r = frtb.tenor_corr()                      # MAR21.46, table 2
    want = {(0, 1): .970, (0, 2): .914, (0, 3): .811, (0, 4): .719, (0, 5): .566, (0, 6): .400, (1, 7): .419, (2, 6): .763, (2, 8): .566,
            (3, 5): .956, (3, 7): .823, (4, 6): .932, (4, 8): .844, (5, 6): .970, (5, 9): .861, (6, 7): .985, (7, 8): .990}
    for (i, j), v in want.items():
        assert r[i, j] == pytest.approx(v, abs=6e-4)
        assert r[j, i] == r[i, j]


def test_bucket_and_scenarios_by_hand():
    rho = np.array([[1, .5], [.5, 1]])
    assert frtb.bucket([3, 4], rho) == pytest.approx(np.sqrt(9 + 16 + 12))
    assert frtb.bucket([5, -5], np.ones((2, 2))) == 0
    assert frtb.scenario_corr(.9, "high") == 1 and frtb.scenario_corr(.9, "low") == pytest.approx(.8)
    assert frtb.scenario_corr(.4, "low") == pytest.approx(.3) and frtb.scenario_corr(1.0, "low") == 1
    assert frtb.across([3, 4], [3, 4], .5) == pytest.approx(np.sqrt(9 + 16 + 12))
    assert frtb.across([1, 1], [3, -3], .5) == pytest.approx(1.0)   # negative sum: S is capped at K


def test_curvature_only_charges_losses():
    assert frtb.curvature([-1, -2], [-3, -4], .25) == 0
    assert frtb.curvature([2, -1], [1, -1], .25) == pytest.approx(np.sqrt(4 + .25 * 2 * (-2)))


def test_revaluation_matches_the_existing_portfolio(pf, mk):
    from dvv import risk
    q = risk.Portfolio(mk.valuation_date, mk.usd, mk.eur.on_shift, mk.eur.basis_zero); q.set_units(mk.eurusd, mk.spx)
    k = q.strikes(np.array(mk.eur.params), mk.eurusd, mk.spx)
    v = q.value(np.array(mk.eur.params), np.zeros((1, 11)), mk.eurusd, mk.spx, mk.vix, mk.fx_vol, k, parts=True)[:, 0]
    assert np.allclose(pf.pv(), v, atol=1e-6)


def test_offsetting_and_scaling(pf):
    assert frtb.sbm(pf, np.zeros(4))["sbm"] == 0
    a = frtb.sbm(pf); b = frtb.sbm(pf, 2 * np.ones(4))
    assert b["sbm"] == pytest.approx(2 * a["sbm"])
    s = frtb.sbm(pf, [1, 0, 0, 0])["scenarios"]["medium"]
    assert s["vega_girr"] == s["curvature_girr"] == s["delta_equity"] == 0          # a swap has delta only
    long_only = frtb.sbm(pf, [0, 0, 0, 1])["scenarios"]["medium"]
    assert long_only["curvature_equity"] == 0 and long_only["vega_equity"] > 0      # a bought option has no curvature charge
    assert frtb.sbm(pf, [0, 0, 0, -1])["scenarios"]["medium"]["curvature_equity"] > 0


def test_shock_shapes():
    assert bb.shock("short up", 0) == pytest.approx(.025) and bb.shock("long" and "steepener", 0) == pytest.approx(-.65 * .025)
    assert bb.shock("flattener", 200.0) == pytest.approx(-.6 * .01)
    assert bb.shock("short up", 4.0) == pytest.approx(.025 * np.exp(-1))


def test_floor_never_raises_a_rate_above_the_observed_one(mk):
    c = mk.eur.discount; t = np.array([.25, 1, 5, 10, 30, 60])
    z = bb.shocked_curve(c, "parallel down", {"parallel": .10, "short": 0, "long": 0}).zero(t)
    assert np.allclose(z, np.minimum(np.minimum(-.015 + .0003 * t, 0), c.zero(t)))


def test_eve_zero_shock_and_bond_formula(mk):
    c = mk.eur.discount; z = {"parallel": 0.0, "short": 0.0, "long": 0.0}
    b = dataclasses.replace(bb.Book(swap=300), cpr_mult={"up": 1.0, "down": 1.0})
    assert all(abs(bb.eve_change(c, b, n, z)) < 1e-8 for n in bb.SCEN)
    k, t = bb.par_rate(c, 7), np.arange(1, 8)
    c1 = bb.shocked_curve(c, "parallel up")
    assert bb.bullet_value(c, c1, 7.0) == pytest.approx(k * c1.df(t).sum() + c1.df(7.0), abs=1e-12)


def test_eve_against_quantlib(mk):
    ql = pytest.importorskip("QuantLib")
    c, T = mk.eur.discount, 10
    c1 = bb.shocked_curve(c, "steepener"); d0 = ql.Date(1, 1, 2027)
    dates = [d0] + [d0 + ql.Period(i, ql.Years) for i in range(1, T + 1)]
    crv = ql.DiscountCurve(dates, [1.0] + [float(c1.df(float(i))) for i in range(1, T + 1)], ql.Thirty360(ql.Thirty360.BondBasis))
    bond = ql.FixedRateBond(0, 100.0, ql.Schedule(dates), [bb.par_rate(c, T)], ql.Thirty360(ql.Thirty360.BondBasis))
    bond.setPricingEngine(ql.DiscountingBondEngine(ql.YieldTermStructureHandle(crv))); ql.Settings.instance().evaluationDate = d0
    assert bond.NPV() / 100 == pytest.approx(bb.bullet_value(c, c1, float(T)), abs=1e-9)


def test_nii_by_hand():
    b = bb.Book(cash=100, float_loans=200, mortgages=0, sight=0, term=0, swap=50)
    assert bb.nii_change(b, .02) == pytest.approx(.02 * (100 + 200 * .75 + 50 * .5))


def test_credit_simulation_converges_to_the_closed_form():
    seg = [(100.0, .02, .5, .2, 10 ** 6)]
    x = bb.simulate_loss(seg, n=400_000)
    assert x.mean() == pytest.approx(1.0, rel=.02)
    assert np.quantile(x, .999) - 1.0 == pytest.approx(bb.asrf_ec(*seg[0][:4]), rel=.04)
    few = bb.simulate_loss([(100.0, .02, .5, .2, 50)], n=400_000)
    assert np.quantile(few, .999) > np.quantile(x, .999)                  # name concentration costs capital
    assert bb.asrf_ec(1, .02, 1, 1e-12) == pytest.approx(0, abs=1e-6) and norm.cdf(0) == .5


def test_aggregation_limits():
    assert bb.aggregate([3, 4], 0) == 5 and bb.aggregate([3, 4], 1) == 7
