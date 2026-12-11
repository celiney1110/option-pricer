import numpy as np
import pandas as pd
import pytest
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.forward import implied_forward


def test_recovers_forward_from_bs_prices():
    S, T, r, q = 100.0, 0.5, 0.04, 0.015
    rows = []
    for K in np.arange(90, 111, 1.0):
        for kind in ("call", "put"):
            p = bs_price(Option(S, K, T, r, 0.2, q=q, kind=kind))
            rows.append(dict(strike=K, kind=kind, bid=p - 0.01, ask=p + 0.01))
    res = implied_forward(pd.DataFrame(rows), S, T)
    assert res["F"] == pytest.approx(S * np.exp((r - q) * T), abs=1e-6)
    assert res["r"] == pytest.approx(r, abs=1e-8)
    assert res["q"] == pytest.approx(q, abs=1e-8)