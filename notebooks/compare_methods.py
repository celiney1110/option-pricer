import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricer.option import Option
from pricer.compare import compare_methods

pd.set_option("display.width", 140)
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.max_columns", None)

# 1) Tableau détaillé pour le call ATM
atm = Option(100, 100, 1.0, 0.05, 0.2)
df = compare_methods(atm)
print("\n=== Call ATM (S=K=100, T=1, r=5%, σ=20%) ===")
print(df.to_string(index=False))
df.to_csv("figures/comparison_atm.csv", index=False)

# 2) ITM / ATM / OTM, call et put : erreur relative
cases = {"ITM": 80, "ATM": 100, "OTM": 120}
summary = []
for kind in ("call", "put"):
    for label, K in cases.items():
        # pour un put, ITM correspond à un strike élevé : on inverse
        K_eff = K if kind == "call" else 200 - K
        d = compare_methods(Option(100, K_eff, 1.0, 0.05, 0.2, kind=kind),
                            tree_steps=(500,), mc_paths=(100_000,))
        for _, r in d.iloc[1:].iterrows():
            summary.append(dict(option=f"{kind} {label} (K={K_eff})", method=r["method"],
                                price=r["price"], rel_error_pct=r["rel_error_%"]))
pivot = pd.DataFrame(summary).pivot(index="option", columns="method", values="rel_error_pct")
print("\n=== Erreur relative (%) : CRR N=500, MC n=100 000 ===")
print(pivot)

# 3) Frontière d'efficacité : erreur vs temps (log-log)
big = compare_methods(atm, tree_steps=(25, 50, 100, 200, 400, 800, 1600),
                      mc_paths=(1_000, 10_000, 100_000, 1_000_000))
fig, ax = plt.subplots(figsize=(8, 5))
for m, marker in [("CRR", "o"), ("MC standard", "s"), ("MC antithétique", "^")]:
    sub = big[big["method"] == m]
    y = sub["abs_error"] if m == "CRR" else sub["ci_half_width"]
    ax.loglog(sub["time_ms"], y, marker=marker, label=m)
ax.set_xlabel("Temps de calcul (ms, log)")
ax.set_ylabel("Erreur (CRR : |prix − BS| ; MC : demi-largeur IC 95 %)")
ax.set_title("Précision vs temps de calcul — call ATM")
ax.legend(); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("figures/efficiency_frontier.png", dpi=150)
plt.show()