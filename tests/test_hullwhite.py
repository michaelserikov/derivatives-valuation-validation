import numpy as np
import pytest
from dvv import hullwhite as H, validation as V


@pytest.fixture(scope="module")
def hwset(mk):
    return V.hw_setup(mk)


def test_calibration_fits_coterminal_swaptions(hwset):
    a, s, mkt, sol, hw = hwset
    for m in mkt:
        jam = hw.swaption(m["expiry"], m["pay_times"], m["taus"], m["strike"])
        assert abs(jam / m["price"] - 1) < 0.005
    assert 1e-4 < a < 0.5 and s > 0


def test_tree_vs_jamshidian(hwset):
    a, s, mkt, sol, hw = hwset
    for m in mkt:
        jam = hw.swaption(m["expiry"], m["pay_times"], m["taus"], m["strike"])
        tr = H.tree_price(hw, [m["expiry"]], m["pay_times"], m["taus"], m["strike"], 192)
        assert abs(tr / jam - 1) < 0.005


def test_bermudan_above_europeans_and_lsmc_agrees(hwset):
    a, s, mkt, sol, hw = hwset
    m = mkt[0]
    eur = max(hw.swaption(x["expiry"], x["pay_times"], x["taus"], x["strike"]) for x in mkt)
    tree = H.tree_price(hw, [1, 2, 3, 4, 5], m["pay_times"], np.ones(5), m["strike"], 96)
    lsm, se = H.lsmc_price(hw, [1, 2, 3, 4, 5], m["pay_times"], np.ones(5), m["strike"], 100_000)
    assert tree > eur and lsm > eur
    assert abs(lsm - tree) < 3 * se


def test_bermudan_vs_quantlib_tree(mk, hwset):
    a, s, mkt, sol, hw = hwset
    m = mkt[0]
    tree = H.tree_price(hw, [1, 2, 3, 4, 5], m["pay_times"], np.ones(5), m["strike"], 96) * V.NOTIONAL
    qlv = V.ql_hw_bermudan(mk, V.Ctx(mk), a, s, m["strike"])
    assert abs(tree / qlv - 1) < 0.01


def test_jamshidian_payer_receiver_parity(hwset):
    a, s, mkt, sol, hw = hwset
    m = mkt[1]
    k = m["strike"] + 0.003
    pay = hw.swaption(m["expiry"], m["pay_times"], m["taus"], k, True)
    rec = hw.swaption(m["expiry"], m["pay_times"], m["taus"], k, False)
    fwd = hw.P0(m["expiry"]) - hw.P0(m["pay_times"][-1]) - k * float(np.sum(m["taus"] * hw.P0(m["pay_times"])))
    assert abs((pay - rec) - fwd) < 1e-10


def test_hw_bond_formula_reprices_curve(hwset):
    a, s, mkt, sol, hw = hwset
    # at t=0 with r = f(0,0) the bond formula returns P(0,T)
    r0 = float(hw.f0(1e-8))
    assert abs(float(hw.bond(1e-9, 5.0, r0)) / float(hw.P0(5.0)) - 1) < 1e-6
