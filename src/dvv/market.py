"""Market snapshot on the valuation date: loads raw data and builds all curves and scalars."""
from __future__ import annotations
from dataclasses import dataclass
import datetime as dt
import numpy as np
import pandas as pd
from . import data, curves

SVENS = curves.SVENSSON


def valuation_date_from_data(yc, eurusd, sp, vix, treas, estr):
    common = set(yc.index) & set(eurusd.index) & set(sp.index) & set(vix.index) & set(treas.index) & set(estr.index)
    return max(common).date()


@dataclass
class Market:
    valuation_date: dt.date
    eur: curves.EurCurves
    usd: curves.Curve
    usd_nodes: tuple
    usd_errs: dict
    eurusd: float
    spx: float
    vix: float
    fx_vol: float
    div_yield: float = 0.013
    norm_vol: float = 0.0080
    black_vol_shifted: float = 0.14
    black_shift: float = 0.03
    haz_cpty: float = 0.0100
    haz_own: float = 0.0060
    recovery: float = 0.40

    def summary(self):
        e = self.eur
        return {
            "valuation_date": str(self.valuation_date),
            "svensson_params": list(e.params),
            "estr_pct": e.estr, "euribor6m_pct": e.euribor6m,
            "overnight_shift_bp": e.on_shift * 1e4,
            "basis_simple_bp": e.basis_simple * 1e4,
            "basis_zero_shift_bp": e.basis_zero * 1e4,
            "eurusd": self.eurusd, "spx": self.spx, "vix": self.vix, "fx_vol_realised_1y": self.fx_vol,
            "usd_zero_1y_pct": float(self.usd.zero(1.0)) * 100, "usd_zero_5y_pct": float(self.usd.zero(5.0)) * 100,
            "eur_disc_zero_5y_pct": float(e.discount.zero(5.0)) * 100,
            "eur_disc_zero_10y_pct": float(e.discount.zero(10.0)) * 100,
        }


def realised_vol(eurusd: pd.Series, date, window=252):
    s = eurusd.loc[:pd.Timestamp(date)].tail(window + 1)
    r = np.log(s).diff().dropna()
    return float(r.std() * np.sqrt(252))


def euribor_for(date, eur6):
    """Monthly Euribor 6M (percent) of the month of `date`, or the latest available before."""
    s = eur6.loc[:pd.Timestamp(date)]
    return float(s.iloc[-1])


def load_market(valuation_date=None) -> Market:
    yc = data.load_ecb_yc()
    estr = data.load_simple("estr.csv")
    eur6 = data.load_simple("euribor6m.csv")
    fx = data.load_simple("eurusd.csv")
    sp = data.load_simple("sp500.csv")
    vix = data.load_simple("vix.csv")
    tr = data.load_treasury()
    if valuation_date is None:
        valuation_date = valuation_date_from_data(yc, fx, sp, vix, tr, estr)
    ts = pd.Timestamp(valuation_date)
    params = [yc.loc[ts, k] for k in SVENS]
    eur = curves.build_eur_curves(valuation_date, params, float(estr.loc[ts]), euribor_for(ts, eur6))
    usd, nt, nz, errs = curves.bootstrap_usd(tr.loc[ts].to_dict(), valuation_date)
    return Market(valuation_date, eur, usd, (nt, nz), errs, float(fx.loc[ts]), float(sp.loc[ts]),
                  float(vix.loc[ts]), realised_vol(fx, ts))
