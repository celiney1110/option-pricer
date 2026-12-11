import numpy as np
import matplotlib.pyplot as plt
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.binomial import crr_price

opt = Option(100, 100, 1.0, 0.05, 0.2)
bs = bs_price(opt)
Ns = np.arange(10, 501)
prices = np.array([crr_price(opt, N) for N in Ns])
smoothed = (prices[:-1] + prices[1:]) / 2      # moyenne N et N+1

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(Ns, prices, lw=0.8, label="CRR")
ax.plot(Ns[:-1], smoothed, lw=1.5, label="Moyenne N et N+1")
ax.axhline(bs, color="k", ls="--", label=f"Black-Scholes = {bs:.4f}")
ax.set_xlabel("Nombre de pas N"); ax.set_ylabel("Prix du call")
ax.set_title("Convergence de l'arbre CRR vers Black-Scholes (call ATM)")
ax.legend(); fig.tight_layout()
fig.savefig("figures/crr_convergence.png", dpi=150)
plt.show()

# Bonus : prime d'exercice anticipé du put
for K in [80, 90, 100, 110, 120]:
    p = Option(100, K, 1.0, 0.05, 0.2, kind="put")
    eu, am = crr_price(p, 1000), crr_price(p, 1000, american=True)
    print(f"K={K:>3}  européen={eu:7.4f}  américain={am:7.4f}  prime={am-eu:.4f}")