from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from pricer.option import Option
from pricer.implied_vol import implied_vol

Q_SPY = 0.013
TARGET_DAYS = [30, 90, 180]


def fetch_chain():
    tk = yf.Ticker("SPY")
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    r_simple = float(yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1]) / 100
    r = np.log(1 + r_simple)                      # taux continu
    today = pd.Timestamp(datetime.now().date())

    expiries = pd.to_datetime(tk.options)
    days = (expiries - today).days
    chosen = sorted({expiries[np.argmin(np.abs(days - d))] for d in TARGET_DAYS})

    rows = []
    for exp in chosen:
        chain = tk.option_chain(exp.strftime("%Y-%m-%d"))
        for kind, df in [("call", chain.calls), ("put", chain.puts)]:
            df = df.assign(kind=kind, expiry=exp)
            rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    data["T"] = (data["expiry"] - today).dt.days / 365
    data["spot"], data["r"] = spot, r
    return data, spot, r


def clean(data: pd.DataFrame, spot: float) -> pd.DataFrame:
    d = data.copy()
    d["mid"] = (d["bid"] + d["ask"]) / 2
    d["moneyness"] = d["strike"] / spot
    otm = ((d["kind"] == "put") & (d["strike"] < spot)) | ((d["kind"] == "call") & (d["strike"] >= spot))
    ok = (
        otm
        & (d["bid"] > 0)
        & ((d["ask"] - d["bid"]) / d["mid"] < 0.5)
        & (d["openInterest"].fillna(0) > 0)
        & d["moneyness"].between(0.7, 1.3)
        & (d["T"] > 0)
    )
    return d[ok].copy()


def add_iv(d: pd.DataFrame) -> pd.DataFrame:
    def iv(row):
        opt = Option(float(row["spot"]), float(row["strike"]), float(row["T"]),
                     float(row["r"]), 0.2, q=Q_SPY, kind=row["kind"])
        return implied_vol(float(row["mid"]), opt)
    d["iv"] = d.apply(iv, axis=1)
    return d.dropna(subset=["iv"])


if __name__ == "__main__":
    raw, spot, r = fetch_chain()
    stamp = datetime.now().strftime("%Y%m%d")
    Path("data").mkdir(exist_ok=True)
    raw.to_csv(f"data/spy_chain_{stamp}.csv", index=False)

    d = add_iv(clean(raw, spot))
    print(f"Spot SPY = {spot:.2f} | r = {r:.4%} | {len(d)} options retenues")

    # 1) Smile par maturité
    fig, ax = plt.subplots(figsize=(9, 5))
    for exp, g in d.groupby("expiry"):
        g = g.sort_values("strike")
        days = int(round(g["T"].iloc[0] * 365))
        ax.plot(g["moneyness"], 100 * g["iv"], marker=".", lw=1, label=f"{exp:%d %b %Y} ({days} j)")
    ax.axvline(1.0, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Moneyness K / S"); ax.set_ylabel("Volatilité implicite (%)")
    ax.set_title(f"Smile de volatilité SPY — {datetime.now():%d/%m/%Y} (puts OTM à gauche, calls OTM à droite)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("figures/spy_smile.png", dpi=150)

    # 2) Notre IV contre celle de Yahoo
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.scatter(100 * d["impliedVolatility"], 100 * d["iv"], s=6)
    lim = [0, 100 * d["iv"].max() * 1.1]
    ax2.plot(lim, lim, "k--", lw=0.8)
    ax2.set_xlabel("IV Yahoo (%)"); ax2.set_ylabel("Notre IV (%)")
    ax2.set_title("Contrôle : notre IV contre Yahoo")
    fig2.tight_layout(); fig2.savefig("figures/spy_iv_check.png", dpi=150)

    # 3) Résumé chiffré : vol ATM et skew 90-110
    for exp, g in d.groupby("expiry"):
        atm = g.iloc[(g["moneyness"] - 1).abs().argmin()]["iv"]
        p90 = g.iloc[(g["moneyness"] - 0.9).abs().argmin()]["iv"]
        c110 = g.iloc[(g["moneyness"] - 1.1).abs().argmin()]["iv"]
        print(f"{exp:%Y-%m-%d} | ATM {atm:.1%} | 90% {p90:.1%} | 110% {c110:.1%} | skew 90-110 = {100*(p90-c110):.1f} pts")
    plt.show()