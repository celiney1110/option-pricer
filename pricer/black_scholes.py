import numpy as np
from scipy.stats import norm
from pricer.option import Option


def d1_d2(opt: Option):
    vol_sqrt_T = opt.sigma * np.sqrt(opt.T)
    d1 = (np.log(opt.S / opt.K) + (opt.r - opt.q + 0.5 * opt.sigma**2) * opt.T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


def bs_price(opt: Option) -> float:
    d1, d2 = d1_d2(opt)
    disc_S = opt.S * np.exp(-opt.q * opt.T)   # action actualisée des dividendes
    disc_K = opt.K * np.exp(-opt.r * opt.T)   # strike actualisé
    if opt.kind == "call":
        return disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
    return disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)


def parity_gap(opt: Option) -> float:
    call = bs_price(opt.bump(kind="call"))
    put = bs_price(opt.bump(kind="put"))
    forward_pv = opt.S * np.exp(-opt.q * opt.T) - opt.K * np.exp(-opt.r * opt.T)
    return call - put - forward_pv