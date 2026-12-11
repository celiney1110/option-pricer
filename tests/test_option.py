import pytest
import numpy as np
from pricer.option import Option

def test_payoff_call_put():
    c = Option(100, 100, 1, 0.05, 0.2, kind="call")
    p = c.bump(kind="put")
    S_T = np.array([80, 100, 120])
    assert np.allclose(c.payoff(S_T), [0, 0, 20])
    assert np.allclose(p.payoff(S_T), [20, 0, 0])

def test_invalid_sigma():
    with pytest.raises(ValueError):
        Option(100, 100, 1, 0.05, 0.0)