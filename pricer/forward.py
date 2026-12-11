import numpy as np
import pandas as pd


def implied_forward(chain: pd.DataFrame, spot: float, T: float,
                    r: float | None = None, band: float = 0.05) -> dict:
    calls = chain[chain["kind"] == "call"][["strike", "bid", "ask"]]
    puts = chain[chain["kind"] == "put"][["strike", "bid", "ask"]]
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    m = m[(m["bid_c"] > 0) & (m["bid_p"] > 0)]
    m["y"] = (m["bid_c"] + m["ask_c"]) / 2 - (m["bid_p"] + m["ask_p"]) / 2

    for width in (band, 2 * band):
        near = m[m["strike"].between(spot * (1 - width), spot * (1 + width))]
        if len(near) >= 5:
            break
    if len(near) < 3:
        raise ValueError("pas assez de paires call/put près de la monnaie")

    if r is None:
        # Méthode 1 : régression, on estime D ET F (marché européen)
        b, a = np.polyfit(near["strike"], near["y"], 1)
        D = -b
        if not 0 < D <= 1.0001:
            raise ValueError(f"facteur d'actualisation incohérent : D={D:.4f}")
        F = a / D
    else:
        # Méthode 2 : D fixé par un taux de marché, on n'estime que F (robuste)
        D = np.exp(-r * T)
        F = float(np.median(near["strike"] + near["y"] / D))

    r_out = -np.log(D) / T
    q = r_out - np.log(F / spot) / T
    return dict(F=F, D=D, r=r_out, q=q, n_pairs=len(near))