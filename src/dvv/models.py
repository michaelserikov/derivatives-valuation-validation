"""Closed-form option models and a Monte Carlo barrier pricer. All prices per unit notional."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def bachelier(F, K, vol, T, call=True, df=1.0):
    """Normal (Bachelier) model on a forward F. Returns df * undiscounted price."""
    s = vol * np.sqrt(T)
    if s <= 0:
        return df * max((F - K) if call else (K - F), 0.0)
    d = (F - K) / s
    if call:
        return df * ((F - K) * norm.cdf(d) + s * norm.pdf(d))
    return df * ((K - F) * norm.cdf(-d) + s * norm.pdf(d))


def bachelier_greeks(F, K, vol, T, call=True):
    s = vol * np.sqrt(T)
    d = (F - K) / s
    delta = norm.cdf(d) if call else -norm.cdf(-d)
    gamma = norm.pdf(d) / s
    vega = np.sqrt(T) * norm.pdf(d)
    return {"delta": delta, "gamma": gamma, "vega": vega}


def black_shifted(F, K, vol, T, shift, call=True, df=1.0):
    """Shifted-lognormal Black model: Black on (F+shift, K+shift)."""
    return black(F + shift, K + shift, vol, T, call, df)


def black(F, K, vol, T, call=True, df=1.0):
    s = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    if call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black_scholes(S, K, r, q, vol, T, call=True):
    """Black-Scholes-Merton with continuous rates r (risk-free) and q (dividend or foreign rate)."""
    F = S * np.exp((r - q) * T)
    return black(F, K, vol, T, call, np.exp(-r * T))


def bs_greeks(S, K, r, q, vol, T, call=True):
    s = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * vol * vol) * T) / s
    eq = np.exp(-q * T)
    delta = eq * norm.cdf(d1) if call else -eq * norm.cdf(-d1)
    gamma = eq * norm.pdf(d1) / (S * s)
    vega = S * eq * norm.pdf(d1) * np.sqrt(T)
    return {"delta": delta, "gamma": gamma, "vega": vega}


def garman_kohlhagen(S, K, r_d, r_f, vol, T, call=True):
    """FX option on S (domestic per foreign); r_d domestic, r_f foreign continuous rates."""
    return black_scholes(S, K, r_d, r_f, vol, T, call)


def strike_from_spot_delta(S, r_d, r_f, vol, T, delta, call=True):
    """Strike for a given (premium-excluded) spot delta, e.g. 0.25 call or -0.25 put."""
    eq = np.exp(-r_f * T)
    if call:
        d1 = norm.ppf(delta / eq)
    else:
        d1 = norm.ppf(1 + delta / eq)  # delta negative
    F = S * np.exp((r_d - r_f) * T)
    return F * np.exp(-d1 * vol * np.sqrt(T) + 0.5 * vol * vol * T)


def _mc_chunk(S, K, B, r, q, vol, T, n_paths, n, rng, bridge):
    dt = T / n
    half = n_paths // 2
    z = rng.standard_normal((half, n))
    z = np.concatenate([z, -z], axis=0)
    drift = (r - q - 0.5 * vol * vol) * dt
    logS = np.log(S) + np.concatenate([np.zeros((z.shape[0], 1)), np.cumsum(drift + vol * np.sqrt(dt) * z, axis=1)], axis=1)
    lb = np.log(B)
    alive = np.all(logS < lb, axis=1)
    if bridge:
        a = lb - logS[:, :-1]
        b = lb - logS[:, 1:]
        p_cross = np.exp(-2.0 * a * b / (vol * vol * dt))
        p_cross = np.where((a > 0) & (b > 0), p_cross, 1.0)
        u = rng.random(p_cross.shape)
        alive &= np.all(u >= p_cross, axis=1)
    disc = np.exp(-r * T)
    ST = np.exp(logS[:, -1])
    barrier = np.where(alive, np.maximum(ST - K, 0.0), 0.0) * disc
    call = np.maximum(ST - K, 0.0) * disc
    put = np.maximum(K - ST, 0.0) * disc
    pair = lambda x: 0.5 * (x[:half] + x[half:])
    return pair(barrier), pair(call), pair(put)


def mc_up_out_call(S, K, B, r, q, vol, T, n_paths=100_000, steps_per_year=252, seed=1, bridge=True, chunk=50_000,
                   return_vanilla=False):
    """Up-and-out call, continuous barrier, zero rebate. Antithetic paths, Brownian bridge correction.
    Returns (price, standard error); with return_vanilla also the MC vanilla call and put on the same paths
    as (call, put, se of call - put)."""
    rng = np.random.default_rng(seed)
    n = max(int(round(steps_per_year * T)), 1)
    bars, calls, puts = [], [], []
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        m -= m % 2
        b, c, p = _mc_chunk(S, K, B, r, q, vol, T, m, n, rng, bridge)
        bars.append(b); calls.append(c); puts.append(p)
        done += m
    bar, call, put = np.concatenate(bars), np.concatenate(calls), np.concatenate(puts)
    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
    if return_vanilla:
        return (float(bar.mean()), se(bar)), (float(call.mean()), float(put.mean()), se(call - put))
    return float(bar.mean()), se(bar)


def bump_greeks(price_fn, x, rel_bump=1e-3, abs_bump=None):
    """Central finite difference delta and gamma of price_fn(x)."""
    h = abs_bump if abs_bump is not None else rel_bump * abs(x)
    up, mid, dn = price_fn(x + h), price_fn(x), price_fn(x - h)
    return {"delta": (up - dn) / (2 * h), "gamma": (up - 2 * mid + dn) / (h * h)}
