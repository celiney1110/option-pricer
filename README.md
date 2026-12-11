# European Option Pricer — Black-Scholes, Binomial Tree, Monte Carlo & Implied Volatility

A from-scratch Python library that prices European options with **three independent methods**, computes and validates the **Greeks**, and calibrates **implied volatility on real SPY option data** to expose the limits of Black-Scholes (volatility smile).

> Personal project built during my M1 *Magistère Banque Finance Assurance* (Université Paris-Dauphine) to apply continuous-time derivatives pricing to market data.

---

## Key results

| | |
|---|---|
| **3 methods agree** | CRR tree and Monte Carlo converge to the Black-Scholes price (10.4506 for S=K=100, T=1, r=5%, σ=20%) |
| **Convergence orders measured** | Tree error ∝ 1/N (0.020 → 0.004 → 0.001 for N = 100 → 500 → 2000); Monte Carlo CI ∝ 1/√n |
| **Variance reduction** | Antithetic variates divide Monte Carlo variance by **≈ 2** at equal cost |
| **Greeks validated** | Closed-form Δ, Γ, ν, Θ, ρ match finite differences to 1e-4 and satisfy the Black-Scholes PDE to 1e-10 |
| **Real-market smile** | SPY on 11/12/2026: ATM vol ≈ 19%, 90–110% skew of **14.2 pts at 1M** flattening to 7.6 pts at 6M |
| **Implied forward** | Extracting the forward from put-call parity removes a 1.5 pt put/call discontinuity in the smile |
| **Tested** | 260+ automated tests (`pytest`) |

---

## 1. Black-Scholes (closed form)

Calls and puts with a continuous dividend yield $q$:

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad d_{1,2} = \frac{\ln(S/K) + (r - q \pm \sigma^2/2)T}{\sigma\sqrt{T}}$$

Put and call are implemented **independently**; put-call parity $C - P = Se^{-qT} - Ke^{-rT}$ is tested on a 162-point grid (error < 1e-10).

## 2. Cox-Ross-Rubinstein binomial tree

Vectorised backward induction ($u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$, risk-neutral $p$ with a no-arbitrage check). Supports **American exercise**.

![figure](figures/crr_convergence.png)

The price oscillates around Black-Scholes with the parity of N (strike on a node or between two nodes); the error envelope decays as 1/N and averaging N and N+1 removes most of it. The American put is worth more than the European one (early-exercise premium), while the American call without dividends equals the European call (Merton).

## 3. Monte Carlo

Exact simulation of $S_T = S\exp\big((r-q-\tfrac{\sigma^2}{2})T + \sigma\sqrt{T}Z\big)$ under the risk-neutral measure, with a 95% confidence interval and reproducible seeds.

![figure](figures/mc_paths.png)

![figure](figures/mc_convergence.png)

**Antithetic variates** ($Z$ and $-Z$) exploit the monotonic payoff; the standard error is computed on pair averages, giving ≈ 2× variance reduction at equal number of payoff evaluations.

## 4. Method comparison

Call ATM (S=K=100, T=1, r=5%, σ=20%), best of repeated runs:

| Method | Setting | Price | Abs. error | 95% CI half-width | Time (ms) |
|---|---|---|---|---|---|
| Black-Scholes | closed form | 10.4506 | 0 | – | 0.04 |
| CRR | N = 100 | 10.4306 | 0.0200 | – | 0.18 |
| CRR | N = 500 | 10.4466 | 0.0040 | – | 0.97 |
| CRR | N = 2000 | 10.4496 | 0.0010 | – | 4.8 |
| MC standard | n = 10⁶ | 10.4532 | 0.0026 | 0.0289 | 17.1 |
| MC antithetic | n = 10⁶ | 10.4565 | 0.0060 | 0.0204 | 12.1 |

![figure](figures/efficiency_frontier.png)

In log-log, Monte Carlo has slope −½ and the tree ≈ −1: for a single-asset vanilla the tree dominates. Monte Carlo's strength is that its convergence rate does not depend on dimension, which makes it the method of choice for path-dependent and multi-asset payoffs. Its relative error degrades strongly for OTM options (rare-event problem).

## 5. Greeks

Closed-form Δ, Γ, ν, Θ, ρ (with dividends), checked against **central finite differences** on any pricer (bump-and-reprice via an immutable `Option.bump()`), with desk units (vega per vol point, theta per day, rho per bp).

![figure](figures/greeks.png)

- Gamma peaks at the money and explodes near expiry; vega is a long-maturity risk.
- Theta mirrors gamma: $\Theta \approx -\tfrac12\sigma^2S^2\Gamma$ for a delta-hedged position.
- Last panel: finite-difference error vs bump size $h$ — truncation ($\propto h^2$) on the right, round-off ($\propto \varepsilon/h$) on the left, optimum near $h \approx 10^{-5}$.

## 6. Implied volatility & SPY smile

**Solver:** Newton-Raphson with analytic vega, automatic fallback to Brent; arbitrage bounds checked first (no implied vol outside them). Round-trip tested (price → vol → price), including 1-week maturities and 5% vols.

**Data:** SPY option chain via `yfinance` (snapshot in `data/` for reproducibility), mid prices, OTM options only, liquidity filters.

**Implied forward:** the forward of each maturity is extracted from put-call parity $C - P = D\,(F - K)$ on near-the-money pairs. SPY options being American, the early-exercise premium biases the slope, so the discount factor is fixed from the T-bill rate and only $F$ is estimated (median across strikes).

![figure](figures/spy_smile_forward.png)

| Maturity | ATM vol | 90% put | 110% call | Skew 90–110 |
|---|---|---|---|---|
| 28 days | 19.4% | 28.6% | 14.5% | 14.2 pts |
| 98 days | 20.1% | 25.1% | 14.6% | 10.5 pts |
| 188 days | 20.8% | 23.7% | 16.1% | 7.6 pts |

*Spot-based moneyness. With the implied forward, ATM vols collapse to ≈ 19% across maturities: the apparent upward term structure was an artefact of the dividend/rate assumption.*

**Reading the smile.** OTM puts trade at much higher vols (53% at 70% moneyness for 1M) because of crash-protection demand, fat left tails and negative spot-vol correlation; the skew is steepest at short maturities. This is the main empirical failure of Black-Scholes — which the market nevertheless uses as a **quoting convention** (vol ↔ price translator).

---

## Project structure

```
pricer/
  option.py          # immutable Option dataclass, bump(), vectorised payoff
  black_scholes.py   # closed form, d1/d2, put-call parity
  binomial.py        # CRR tree, European & American
  monte_carlo.py     # GBM simulation, CI, antithetic variates
  compare.py         # timing & accuracy comparison
  greeks.py          # closed-form & finite-difference Greeks
  implied_vol.py     # arbitrage bounds, Newton + Brent solver
  forward.py         # implied forward from put-call parity
notebooks/           # scripts producing every figure and table
tests/               # pytest suite
data/                # SPY option chain snapshot
figures/             # generated charts
```

## Run it

```bash
git clone https://github.com/celiney1110/option-pricer.git
cd option-pricer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q
python -m notebooks.convergence_crr
python -m notebooks.convergence_mc
python -m notebooks.compare_methods
python -m notebooks.greeks_plots
python -m notebooks.smile_spy            # downloads a fresh SPY chain
python -m notebooks.smile_spy_forward    # smile with implied forward
```

## Limitations & possible extensions

- **Model:** constant volatility and log-normal returns, contradicted by the smile → local volatility (Dupire), Heston, SABR.
- **SPY options are American:** treated as European for implied vol (small effect for OTM); SPX (European) would be cleaner.
- **Rates & dividends:** discounting on the 3M T-bill; an OIS/SOFR curve and discrete dividends would be more accurate.
- **Numerics:** Richardson extrapolation for CRR; control variates and importance sampling for Monte Carlo.
- **Products:** barriers, Asians, autocallables via Monte Carlo.

## Author

Céline YING — Magistère Banque Finance Assurance, Université Paris-Dauphine. Looking for a gap-year internship in markets (trading, sales, structuring).