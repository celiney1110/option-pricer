import numpy as np
import pytest
from pricer.option import Option
from pricer.black_scholes import bs_price, parity_gap


def test_reference_value():
    # Valeur de référence classique (Hull) : S=K=100, T=1, r=5%, σ=20% -> call ≈ 10.4506
    opt = Option(100, 100, 1.0, 0.05, 0.2)
    assert bs_price(opt) == pytest.approx(10.4506, abs=1e-4)


@pytest.mark.parametrize("S", [80, 100, 120])
@pytest.mark.parametrize("K", [90, 100, 110])
@pytest.mark.parametrize("T", [0.1, 1.0, 3.0])
@pytest.mark.parametrize("sigma", [0.1, 0.3, 0.6])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_put_call_parity(S, K, T, sigma, q):
    opt = Option(S, K, T, 0.03, sigma, q=q)
    assert abs(parity_gap(opt)) < 1e-10


def test_bounds():
    opt = Option(100, 100, 1.0, 0.05, 0.2)
    c = bs_price(opt)
    # Un call vaut au moins sa valeur intrinsèque forward et au plus l'action
    assert max(100 - 100 * np.exp(-0.05), 0) <= c <= 100