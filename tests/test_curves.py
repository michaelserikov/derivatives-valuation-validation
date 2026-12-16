import numpy as np, datetime as dt
from dvv import data, curves as C, market


def test_svensson_rebuilds_ecb_spot_rates():
    yc = data.load_ecb_yc()
    rng = np.random.default_rng(1)
    for i in rng.choice(len(yc), 5, replace=False):
        p = yc.iloc[i][C.SVENSSON].values.astype(float)
        for m in (1, 5, 10, 30):
            assert abs(float(C.svensson_zero(m, p)) - yc.iloc[i][f"SR_{m}Y"]) < 1e-6


def test_valuation_date_and_overnight_point(mk):
    assert mk.valuation_date == dt.date(2026, 12, 15)
    on = float(mk.eur.discount.zero(1.0 / 365.0))
    assert abs(on * 100 - mk.eur.estr) < 1e-9


def test_discount_factors_positive_and_decreasing(mk):
    t = np.linspace(0.01, 40, 400)
    for c in (mk.eur.discount, mk.eur.projection, mk.usd):
        df = c.df(t)
        assert np.all(df > 0) and np.all(np.diff(df) < 0)


def test_projection_reproduces_euribor_within_1bp(mk):
    v = mk.valuation_date
    r = C.simple_rate(mk.eur.projection, v, C.add_months(v, 6))
    assert abs(r * 100 - mk.eur.euribor6m) < 0.01


def test_simple_basis_close_to_zero_shift_basis(mk):
    assert abs(mk.eur.basis_simple - mk.eur.basis_zero) < 1e-4


def test_usd_bootstrap_reprices_par_bonds(mk):
    assert max(abs(e) for e in mk.usd_errs.values()) < 1e-8
    assert len(mk.usd_errs) >= 7
