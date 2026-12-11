from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricer.option import Option
from pricer.implied_vol import implied_vol
from pricer.forward import implied_forward

# 1) Relire le dernier snapshot (mêmes données qu'à l'étape 6)
path = sorted(Path("data").glob("spy_chain_*.csv"))[-1]
raw = pd.read_csv(path, parse_dates=["expiry"])
spot, r_tbill = float(raw["spot"].iloc[0]), float(raw["r"].iloc[0])
print(f"Snapshot : {path.name} | spot = {spot:.2f} | r T-bill = {r_tbill:.3%}\n")

# 2) Forward implicite par maturité
fwd = {}
for exp, g in raw.groupby("expiry"):
    T = float(g["T"].iloc[0])
    fwd[exp] = implied_forward(g, spot, T, r=r_tbill)
    f = fwd[exp]
    print(f"{exp:%Y-%m-%d} | F = {f['F']:.2f} (F/S = {f['F']/spot:.4f}) | "
          f"r implicite = {f['r']:.3%} | q implicite = {f['q']:.3%} | {f['n_pairs']} paires")

# 3) Nettoyage : OTM par rapport au FORWARD
d = raw.copy()
d["F"] = d["expiry"].map(lambda e: fwd[e]["F"])
d["r_imp"] = d["expiry"].map(lambda e: fwd[e]["r"])
d["q_imp"] = d["expiry"].map(lambda e: fwd[e]["q"])
d["mid"] = (d["bid"] + d["ask"]) / 2
d["k_fwd"] = d["strike"] / d["F"]                       # moneyness forward
otm = ((d["kind"] == "put") & (d["strike"] < d["F"])) | ((d["kind"] == "call") & (d["strike"] >= d["F"]))
ok = otm & (d["bid"] > 0) & ((d["ask"] - d["bid"]) / d["mid"] < 0.5) \
     & (d["openInterest"].fillna(0) > 0) & d["k_fwd"].between(0.7, 1.3)
d = d[ok].copy()

def iv(row):
    opt = Option(spot, float(row["strike"]), float(row["T"]), float(row["r_imp"]),
                 0.2, q=float(row["q_imp"]), kind=row["kind"])
    return implied_vol(float(row["mid"]), opt)

d["iv"] = d.apply(iv, axis=1)
d = d.dropna(subset=["iv"])

# 4) Smile en moneyness forward
fig, ax = plt.subplots(figsize=(9, 5))
for exp, g in d.groupby("expiry"):
    g = g.sort_values("strike")
    days = int(round(g["T"].iloc[0] * 365))
    ax.plot(g["k_fwd"], 100 * g["iv"], marker=".", lw=1, label=f"{exp:%d %b %Y} ({days} j)")
ax.axvline(1.0, color="grey", ls=":", lw=0.8)
ax.set_xlabel("Moneyness forward K / F"); ax.set_ylabel("Volatilité implicite (%)")
ax.set_title("Smile SPY avec forward implicite (parité call-put)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("figures/spy_smile_forward.png", dpi=150)

# 5) Contrôle du saut à la frontière put/call
for exp, g in d.groupby("expiry"):
    put_side = g[g["kind"] == "put"].sort_values("strike").iloc[-1]
    call_side = g[g["kind"] == "call"].sort_values("strike").iloc[0]
    print(f"{exp:%Y-%m-%d} | saut put→call à la monnaie : {100*(call_side['iv'] - put_side['iv']):+.2f} pts")
plt.show()