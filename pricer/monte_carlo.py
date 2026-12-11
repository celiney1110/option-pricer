from dataclasses import dataclass
import numpy as np
from pricer.option import Option


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float


def mc_price(opt: Option, n_paths: int = 100_000, antithetic: bool = False, seed=None) -> MCResult:
    rng = np.random.default_rng(seed)
    disc = np.exp(-opt.r * opt.T)
    drift = (opt.r - opt.q - 0.5 * opt.sigma**2) * opt.T
    vol = opt.sigma * np.sqrt(opt.T)

    if antithetic:
        Z = rng.standard_normal(n_paths // 2)
        pay_up = opt.payoff(opt.S * np.exp(drift + vol * Z))
        pay_dn = opt.payoff(opt.S * np.exp(drift - vol * Z))
        X = disc * 0.5 * (pay_up + pay_dn)          # une valeur par paire
    else:
        Z = rng.standard_normal(n_paths)
        X = disc * opt.payoff(opt.S * np.exp(drift + vol * Z))

    price = X.mean()
    se = X.std(ddof=1) / np.sqrt(len(X))
    return MCResult(price, se, price - 1.96 * se, price + 1.96 * se)


def simulate_paths(opt: Option, n_paths: int = 20, n_steps: int = 252, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = opt.T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    log_inc = (opt.r - opt.q - 0.5 * opt.sigma**2) * dt + opt.sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(log_inc, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return opt.S * np.exp(log_paths)