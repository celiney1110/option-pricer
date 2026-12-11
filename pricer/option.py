from dataclasses import dataclass, replace
from typing import Literal

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class Option:
    S: float              # spot
    K: float              # strike
    T: float              # maturité en années
    r: float              # taux sans risque continu
    sigma: float          # volatilité annuelle
    q: float = 0.0        # dividende continu
    kind: OptionType = "call"

    def __post_init__(self):
        if self.S <= 0 or self.K <= 0:
            raise ValueError("S et K doivent être > 0")
        if self.T <= 0:
            raise ValueError("T doit être > 0")
        if self.sigma <= 0:
            raise ValueError("sigma doit être > 0")
        if self.kind not in ("call", "put"):
            raise ValueError("kind doit être 'call' ou 'put'")

    def bump(self, **changes) -> "Option":
        return replace(self, **changes)

    def payoff(self, S_T):
        import numpy as np
        if self.kind == "call":
            return np.maximum(S_T - self.K, 0.0)
        return np.maximum(self.K - S_T, 0.0)