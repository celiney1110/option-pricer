import numpy as np
from pricer.option import Option


def crr_price(opt: Option, N: int = 500, american: bool = False) -> float:
    dt = opt.T / N
    u = np.exp(opt.sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-opt.r * dt)
    p = (np.exp((opt.r - opt.q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"p={p:.4f} hors de ]0,1[ : augmenter N (arbitrage dans l'arbre)")

    j = np.arange(N + 1)                   # j = nombre de baisses
    S_T = opt.S * u ** (N - j) * d ** j    # prix terminaux, du plus haut au plus bas
    V = opt.payoff(S_T)

    for i in range(N - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            k = np.arange(i + 1)
            S_i = opt.S * u ** (i - k) * d ** k
            V = np.maximum(V, opt.payoff(S_i))

    return float(V[0])