import numpy as np
from scipy.optimize import brentq
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.greeks import bs_greeks

SIGMA_MIN, SIGMA_MAX = 1e-4, 5.0


def no_arb_bounds(opt: Option):
    fwd_S = opt.S * np.exp(-opt.q * opt.T)
    pv_K = opt.K * np.exp(-opt.r * opt.T)
    if opt.kind == "call":
        return max(fwd_S - pv_K, 0.0), fwd_S
    return max(pv_K - fwd_S, 0.0), pv_K


def implied_vol(price: float, opt: Option, tol: float = 1e-8, max_iter: int = 50) -> float:
    low, high = no_arb_bounds(opt)
    if not (low < price < high):
        return np.nan

    sigma = 0.2
    for _ in range(max_iter):
        o = opt.bump(sigma=sigma)
        diff = bs_price(o) - price
        if abs(diff) < tol:
            return sigma
        vega = bs_greeks(o)["vega"]
        if vega < 1e-8:
            break
        sigma -= diff / vega
        if not (SIGMA_MIN < sigma < SIGMA_MAX):
            break

    f = lambda s: bs_price(opt.bump(sigma=s)) - price
    try:
        return brentq(f, SIGMA_MIN, SIGMA_MAX, xtol=tol)
    except ValueError:
        return np.nan