import time
import numpy as np
import pandas as pd
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.binomial import crr_price
from pricer.monte_carlo import mc_price


def best_time(fn, repeat: int = 5):
    best, out = np.inf, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def compare_methods(opt: Option, tree_steps=(100, 500, 2000),
                    mc_paths=(10_000, 100_000, 1_000_000), seed: int = 42) -> pd.DataFrame:
    ref, t_bs = best_time(lambda: bs_price(opt))
    rows = [dict(method="Black-Scholes", setting="formule fermée", price=ref,
                 abs_error=0.0, ci_half_width=np.nan, time_ms=1e3 * t_bs)]

    for N in tree_steps:
        p, t = best_time(lambda: crr_price(opt, N))
        rows.append(dict(method="CRR", setting=f"N={N}", price=p,
                         abs_error=abs(p - ref), ci_half_width=np.nan, time_ms=1e3 * t))

    for anti in (False, True):
        for n in mc_paths:
            res, t = best_time(lambda: mc_price(opt, n, antithetic=anti, seed=seed), repeat=3)
            rows.append(dict(method="MC antithétique" if anti else "MC standard",
                             setting=f"n={n:,}", price=res.price,
                             abs_error=abs(res.price - ref),
                             ci_half_width=1.96 * res.std_error, time_ms=1e3 * t))

    df = pd.DataFrame(rows)
    df["rel_error_%"] = 100 * df["abs_error"] / ref
    return df