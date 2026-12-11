import pytest
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.binomial import crr_price


@pytest.mark.parametrize("kind", ["call", "put"])
def test_converges_to_bs(kind):
    opt = Option(100, 100, 1.0, 0.05, 0.2, q=0.01, kind=kind)
    assert crr_price(opt, N=2000) == pytest.approx(bs_price(opt), abs=5e-3)


def test_american_put_geq_european():
    opt = Option(100, 110, 1.0, 0.05, 0.2, kind="put")
    assert crr_price(opt, 500, american=True) > crr_price(opt, 500)


def test_american_call_no_dividend_equals_european():
    opt = Option(100, 100, 1.0, 0.05, 0.2, kind="call")
    assert crr_price(opt, 500, american=True) == pytest.approx(crr_price(opt, 500), abs=1e-10)