import pytest
from pricer.option import Option
from pricer.greeks import bs_greeks, fd_greeks
from pricer.black_scholes import bs_price


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [80, 100, 120])
@pytest.mark.parametrize("T", [0.25, 1.0, 2.0])
def test_closed_form_matches_fd(kind, K, T):
    opt = Option(100, K, T, 0.03, 0.25, q=0.01, kind=kind)
    cf, fd = bs_greeks(opt), fd_greeks(opt)
    for g in cf:
        assert cf[g] == pytest.approx(fd[g], rel=1e-4, abs=1e-6), g


def test_gamma_vega_same_for_call_put():
    c = Option(100, 105, 1.0, 0.03, 0.2, q=0.01)
    p = c.bump(kind="put")
    gc, gp = bs_greeks(c), bs_greeks(p)
    assert gc["gamma"] == pytest.approx(gp["gamma"])
    assert gc["vega"] == pytest.approx(gp["vega"])


def test_delta_parity():
    c = Option(100, 105, 1.0, 0.03, 0.2, q=0.01)
    p = c.bump(kind="put")
    import numpy as np
    assert bs_greeks(c)["delta"] - bs_greeks(p)["delta"] == pytest.approx(np.exp(-0.01))


def test_bs_pde():
    # Θ + (r−q)SΔ + ½σ²S²Γ − rV = 0
    opt = Option(100, 95, 0.7, 0.04, 0.3, q=0.02)
    g, V = bs_greeks(opt), bs_price(opt)
    lhs = g["theta"] + (opt.r - opt.q) * opt.S * g["delta"] \
          + 0.5 * opt.sigma**2 * opt.S**2 * g["gamma"] - opt.r * V
    assert abs(lhs) < 1e-10