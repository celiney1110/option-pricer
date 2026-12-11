import numpy as np
import matplotlib.pyplot as plt
from pricer.option import Option
from pricer.black_scholes import bs_price
from pricer.monte_carlo import mc_price, simulate_paths

opt = Option(100, 100, 1.0, 0.05, 0.2)
bs = bs_price(opt)

# 1) Trajectoires GBM
paths = simulate_paths(opt, n_paths=30, seed=0)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(np.linspace(0, opt.T, paths.shape[1]), paths.T, lw=0.7)
ax.axhline(opt.K, color="k", ls="--", label="Strike")
ax.set_xlabel("Temps (années)"); ax.set_ylabel("Prix du sous-jacent")
ax.set_title("30 trajectoires de GBM sous la mesure risque-neutre"); ax.legend()
fig.tight_layout(); fig.savefig("figures/mc_paths.png", dpi=150)

# 2) Convergence avec IC 95 %
ns = np.logspace(2, 6, 25).astype(int)
fig, ax = plt.subplots(figsize=(9, 5))
for anti, label in [(False, "Standard"), (True, "Antithétique")]:
    res = [mc_price(opt, n, antithetic=anti, seed=123) for n in ns]
    p = np.array([r.price for r in res])
    lo = np.array([r.ci_low for r in res]); hi = np.array([r.ci_high for r in res])
    ax.plot(ns, p, marker="o", ms=3, label=label)
    ax.fill_between(ns, lo, hi, alpha=0.2)
ax.axhline(bs, color="k", ls="--", label=f"Black-Scholes = {bs:.4f}")
ax.set_xscale("log"); ax.set_xlabel("Nombre de simulations n (échelle log)")
ax.set_ylabel("Prix du call"); ax.set_title("Convergence Monte Carlo et IC à 95 %")
ax.legend(); fig.tight_layout(); fig.savefig("figures/mc_convergence.png", dpi=150)

# 3) Gain de variance
plain = mc_price(opt, 1_000_000, seed=9)
anti = mc_price(opt, 1_000_000, antithetic=True, seed=9)
ratio = (plain.std_error / anti.std_error) ** 2
print(f"Standard     : {plain.price:.4f} ± {1.96*plain.std_error:.4f}")
print(f"Antithétique : {anti.price:.4f} ± {1.96*anti.std_error:.4f}")
print(f"Réduction de variance : x{ratio:.2f} (équivaut à {ratio:.1f} fois plus de simulations)")
plt.show()