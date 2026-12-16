from _common import *
import numpy as np
from dvv import market, validation as V, hullwhite as H, instruments as I

mk = market.load_market()
prices = V.price_all(mk, mc_paths=200_000)
save("prices.json", prices)

# volatility sensitivity: 50 / 80 / 120 bp normal
v, d, p = mk.valuation_date, mk.eur.discount, mk.eur.projection
sens = {}
atm = I.cap_atm_strike(v, 5, d, p)
S = I.swaption_price(v, 1, 5, 0.0, d, p, 0.008, True, V.NOTIONAL)[1]
for bp in (50, 80, 120):
    vol = bp / 1e4
    a, s, mkt, sol = H.calibrate(d, vol)
    hw = H.HW(d, a, s)
    k = mkt[0]["strike"]
    sens[str(bp)] = {"cap_5y_atm": I.cap_floor_price(v, 5, atm, d, p, vol, "bachelier", notional=V.NOTIONAL),
                     "swaption_1y5y_payer_atm": I.swaption_price(v, 1, 5, S, d, p, vol, True, V.NOTIONAL)[0],
                     "hw_a": a, "hw_sigma": s,
                     "bermudan_tree_10m": H.tree_price(hw, [1, 2, 3, 4, 5], mkt[0]["pay_times"], np.ones(5), k, 96) * V.NOTIONAL}
save("vol_sensitivity.json", sens)
print(json.dumps(sens, indent=1))
print(json.dumps(prices["irs"], indent=1))
