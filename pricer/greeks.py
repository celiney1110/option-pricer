import numpy as np
from scipy.stats import norm
from pricer.option import Option
from pricer.black_scholes import bs_price, d1_d2


def bs_greeks(opt: Option) -> dict:
    d1, d2 = d1_d2(opt)
    S, K, T, r, q, sig = opt.S, opt.K, opt.T, opt.r, opt.q, opt.sigma
    dfq, dfr = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    sqrtT = np.sqrt(T)

    gamma = dfq * pdf / (S * sig * sqrtT)
    vega = S * dfq * pdf * sqrtT
    decay = -S * dfq * pdf * sig / (2 * sqrtT)       # érosion liée à la vol

    if opt.kind == "call":
        delta = dfq * norm.cdf(d1)
        theta = decay - r * K * dfr * norm.cdf(d2) + q * S * dfq * norm.cdf(d1)
        rho = K * T * dfr * norm.cdf(d2)
    else:
        delta = dfq * (norm.cdf(d1) - 1)
        theta = decay + r * K * dfr * norm.cdf(-d2) - q * S * dfq * norm.cdf(-d1)
        rho = -K * T * dfr * norm.cdf(-d2)

    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def fd_greeks(opt: Option, pricer=bs_price) -> dict:
    hS = 1e-3 * opt.S
    hv, hT, hr = 1e-4, 1e-5, 1e-5
    V0 = pricer(opt)
    up, dn = pricer(opt.bump(S=opt.S + hS)), pricer(opt.bump(S=opt.S - hS))
    return dict(
        delta=(up - dn) / (2 * hS),
        gamma=(up - 2 * V0 + dn) / hS**2,
        vega=(pricer(opt.bump(sigma=opt.sigma + hv)) - pricer(opt.bump(sigma=opt.sigma - hv))) / (2 * hv),
        theta=-(pricer(opt.bump(T=opt.T + hT)) - pricer(opt.bump(T=opt.T - hT))) / (2 * hT),
        rho=(pricer(opt.bump(r=opt.r + hr)) - pricer(opt.bump(r=opt.r - hr))) / (2 * hr),
    )


def desk_units(g: dict) -> dict:
    out = dict(g)
    out["vega_1pct"] = g["vega"] / 100        # par point de vol
    out["theta_1d"] = g["theta"] / 365        # par jour calendaire
    out["rho_1bp"] = g["rho"] / 10_000        # par point de base
    return out