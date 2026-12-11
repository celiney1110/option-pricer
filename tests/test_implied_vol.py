import numpy as np
import pytest
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.implied_vol import implied_vol, no_arb_bounds


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [60, 90, 100, 110, 150])
@pytest.mark.parametrize("T", [0.02, 0.5, 2.0])
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
def test_round_trip(kind, K, T, sigma):
    opt = Option(100, K, T, 0.04, sigma, q=0.013, kind=kind)
    price = bs_price(opt)
    low, _ = no_arb_bounds(opt)
    if price - low < 1e-4:
        pytest.skip("valeur temps quasi nulle : vol non identifiable")
    assert implied_vol(price, opt) == pytest.approx(sigma, abs=1e-5)


def test_out_of_bounds_returns_nan():
    opt = Option(100, 100, 1.0, 0.04, 0.2)
    assert np.isnan(implied_vol(150.0, opt))   # call > action : arbitrage
    assert np.isnan(implied_vol(0.0, opt))     # sous la valeur intrinsèque