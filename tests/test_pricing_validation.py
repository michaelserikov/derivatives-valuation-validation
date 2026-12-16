import numpy as np
import pytest
from dvv import validation as V, instruments as I, models


@pytest.fixture(scope="module")
def bench(mk):
    return V.bench_rows(mk, mc_paths=100_000)


def test_quantlib_benchmark_all_rows_pass(bench):
    bad = [r["check"] for r in bench if not r["passed"]]
    assert not bad, bad
    assert len(bench) >= 30


def test_irs_matches_quantlib_to_1e6_notional(bench):
    rows = [r for r in bench if r["check"].startswith("IRS") and "NPV" in r["check"]]
    assert len(rows) == 4 and all(r["difference"] < 10.0 for r in rows)


def test_parity_rows_pass(mk):
    rows = V.parity_rows(mk, mc_paths=100_000)
    assert all(r["passed"] for r in rows) and len(rows) >= 20


def test_greeks_analytic_vs_bump(mk):
    rows = V.greek_rows(mk)
    assert all(r["passed"] for r in rows) and len(rows) >= 14


def test_stress_directions(mk):
    rows = V.stress_rows(mk)
    assert all(r["passed"] for r in rows) and len(rows) >= 15


def test_irs_at_par_has_zero_npv(mk):
    d, p, v = mk.eur.discount, mk.eur.projection, mk.valuation_date
    par = I.IRS(v, 10, 0.0, 1e7).par_rate(d, p)
    assert abs(I.IRS(v, 10, par, 1e7).npv(d, p)) < 1e-6


def test_cap_decreasing_in_strike(mk):
    d, p, v = mk.eur.discount, mk.eur.projection, mk.valuation_date
    prices = [I.cap_floor_price(v, 5, k, d, p, 0.008) for k in (0.01, 0.02, 0.03, 0.04, 0.05)]
    assert all(np.diff(prices) < 0)


def test_bachelier_matches_black_for_small_vol():
    # for small vol and F>>0 shifted Black with vol/(F+shift) approximates Bachelier
    F, K, T = 0.03, 0.03, 2.0
    b = models.bachelier(F, K, 0.008, T)
    s = models.black_shifted(F, K, 0.008 / (F + 0.03), T, 0.03)
    assert abs(b - s) / b < 0.01


def test_fx_forward_covered_interest_parity(mk):
    T = 1.0
    F = I.fx_forward(mk.eurusd, mk.usd, mk.eur.discount, T)
    lhs = F / mk.eurusd
    rhs = np.exp((float(mk.usd.zero(T)) - float(mk.eur.discount.zero(T))) * T)
    assert abs(lhs - rhs) < 1e-12


def test_25_delta_strike_has_25_delta(mk):
    S, rd, rf, vol, T = 1.07, 0.04, 0.02, 0.06, 1.0
    k = models.strike_from_spot_delta(S, rd, rf, vol, T, 0.25, True)
    assert abs(models.bs_greeks(S, k, rd, rf, vol, T, True)["delta"] - 0.25) < 1e-10
