import pytest
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.monte_carlo import mc_price


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True])
def test_mc_close_to_bs(kind, antithetic):
    opt = Option(100, 100, 1.0, 0.05, 0.2, q=0.01, kind=kind)
    res = mc_price(opt, 200_000, antithetic=antithetic, seed=42)
    assert abs(res.price - bs_price(opt)) < 4 * res.std_error


def test_reproducible():
    opt = Option(100, 100, 1.0, 0.05, 0.2)
    assert mc_price(opt, 10_000, seed=1).price == mc_price(opt, 10_000, seed=1).price


def test_antithetic_reduces_error():
    opt = Option(100, 100, 1.0, 0.05, 0.2)
    plain = mc_price(opt, 100_000, seed=7)
    anti = mc_price(opt, 100_000, antithetic=True, seed=7)
    assert anti.std_error < plain.std_error