"""Interest rate, FX and equity instruments priced from scratch (multi-curve for EUR)."""
from __future__ import annotations
from dataclasses import dataclass
import datetime as dt
import numpy as np
from . import models
from .curves import Curve, add_months, year_frac_365


def schedule(start: dt.date, years: float, months: int):
    """Unadjusted schedule start .. start+years, step `months`, generated from the start date."""
    n = int(round(years * 12 / months))
    return [add_months(start, months * i) for i in range(n + 1)]


def yf_act360(d0, d1):
    return (d1 - d0).days / 360.0


def yf_30360(d0, d1):
    d0d, d1d = min(d0.day, 30), d1.day
    if d1d == 31 and d0d == 30:
        d1d = 30
    return ((d1.year - d0.year) * 360 + (d1.month - d0.month) * 30 + (d1d - d0d)) / 360.0


@dataclass
class IRS:
    """Plain vanilla EUR swap, fixed annual 30/360 vs Euribor 6M semi-annual ACT/360, no calendar."""
    start: dt.date
    years: float
    fixed_rate: float
    notional: float = 10_000_000.0
    payer: bool = True            # pays fixed
    float_shift_days: int = 0     # shifts floating period dates (used to model different fixing dates)

    def fixed_dates(self):
        return schedule(self.start, self.years, 12)

    def float_dates(self):
        d = schedule(self.start, self.years, 6)
        if self.float_shift_days:
            d = [d[0]] + [x + dt.timedelta(days=self.float_shift_days) for x in d[1:]]
        return d

    def annuity(self, disc: Curve):
        d = self.fixed_dates()
        return sum(yf_30360(a, b) * disc.df_date(b) for a, b in zip(d[:-1], d[1:]))

    def float_pv(self, disc: Curve, proj: Curve):
        d = self.float_dates()
        pv = 0.0
        for a, b in zip(d[:-1], d[1:]):
            tau = yf_act360(a, b)
            fwd = (proj.df_date(a) / proj.df_date(b) - 1.0) / tau
            pv += tau * fwd * disc.df_date(b)
        return pv

    def par_rate(self, disc, proj):
        return self.float_pv(disc, proj) / self.annuity(disc)

    def npv(self, disc, proj):
        v = self.notional * (self.float_pv(disc, proj) - self.fixed_rate * self.annuity(disc))
        return v if self.payer else -v


def forward_swap(start, years, disc, proj, fixed_rate=0.0, notional=1.0):
    return IRS(start, years, fixed_rate, notional)


@dataclass
class Caplet:
    fix: dt.date
    start: dt.date
    end: dt.date


def cap_schedule(val_date, years):
    """Cap: caplets from 6M to `years`, first period (fixing today) excluded as in the market."""
    d = schedule(val_date, years, 6)
    return [Caplet(a, a, b) for a, b in zip(d[1:-1], d[2:])]


def cap_floor_price(val_date, years, strike, disc, proj, vol, model="bachelier", shift=0.03, cap=True, notional=1.0):
    total = 0.0
    for c in cap_schedule(val_date, years):
        tau = yf_act360(c.start, c.end)
        fwd = (proj.df_date(c.start) / proj.df_date(c.end) - 1.0) / tau
        T = year_frac_365(val_date, c.fix)
        dfp = disc.df_date(c.end)
        if model == "bachelier":
            p = models.bachelier(fwd, strike, vol, T, cap, 1.0)
        else:
            p = models.black_shifted(fwd, strike, vol, T, shift, cap, 1.0)
        total += tau * dfp * p
    return notional * total


def cap_atm_strike(val_date, years, disc, proj):
    """ATM strike = annuity-weighted average of the caplet forwards (cap-floor parity strike)."""
    num = den = 0.0
    for c in cap_schedule(val_date, years):
        tau = yf_act360(c.start, c.end)
        fwd = (proj.df_date(c.start) / proj.df_date(c.end) - 1.0) / tau
        w = tau * disc.df_date(c.end)
        num += w * fwd
        den += w
    return num / den


def swaption_price(val_date, expiry_years, tenor_years, strike, disc, proj, vol, payer=True, notional=1.0):
    """European swaption, Bachelier on the forward par swap rate with the OIS-discounted annuity."""
    start = add_months(val_date, int(round(expiry_years * 12)))
    sw = IRS(start, tenor_years, strike, 1.0)
    A = sw.annuity(disc)
    S = sw.par_rate(disc, proj)
    T = year_frac_365(val_date, start)
    return notional * models.bachelier(S, strike, vol, T, payer, A), S, A


def fx_forward(spot, disc_dom: Curve, disc_for: Curve, T):
    """EURUSD style: spot is domestic per foreign. F = S * P_for(T) / P_dom(T)."""
    return spot * float(disc_for.df(T)) / float(disc_dom.df(T))


def zero_cc(curve: Curve, T):
    return float(curve.zero(T))
