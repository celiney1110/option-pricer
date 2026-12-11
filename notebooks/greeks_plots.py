import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricer.option import Option
from pricer.greeks import bs_greeks, fd_greeks, desk_units

# 1) Tableau formule fermée vs différences finies
opt = Option(100, 100, 1.0, 0.05, 0.2, q=0.01)
cf, fd = bs_greeks(opt), fd_greeks(opt)
tab = pd.DataFrame({"formule fermée": cf, "diff. finies": fd})
tab["écart relatif"] = (tab["formule fermée"] - tab["diff. finies"]).abs() / tab["formule fermée"].abs()
pd.set_option("display.float_format", "{:.6g}".format)
print(tab)
print("\nUnités desk :", {k: round(v, 4) for k, v in desk_units(cf).items()})

# 2) Greeks en fonction du spot, pour 3 maturités
spots = np.linspace(50, 150, 201)
maturities = [0.1, 0.5, 2.0]
names = ["delta", "gamma", "vega", "theta", "rho"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for T in maturities:
    data = {n: [] for n in names}
    for S in spots:
        g = bs_greeks(Option(S, 100, T, 0.05, 0.2, q=0.01))
        for n in names:
            data[n].append(g[n])
    for ax, n in zip(axes.flat, names):
        ax.plot(spots, data[n], label=f"T={T}")
for ax, n in zip(axes.flat, names):
    ax.axvline(100, color="grey", ls=":", lw=0.8)
    ax.set_title(n.capitalize() + " (call)"); ax.set_xlabel("Spot S")
axes[0, 0].legend()

# 3) Erreur des différences finies selon h (compromis troncature / arrondi)
hs = np.logspace(-10, 0, 60)
from pricer.black_scholes import bs_price
exact = cf["delta"]
err = [abs((bs_price(opt.bump(S=100 + h)) - bs_price(opt.bump(S=100 - h))) / (2 * h) - exact) for h in hs]
ax = axes[1, 2]
ax.loglog(hs, err)
ax.set_title("Erreur du delta par diff. finies"); ax.set_xlabel("pas h"); ax.set_ylabel("|erreur|")

fig.tight_layout(); fig.savefig("figures/greeks.png", dpi=150)
plt.show()