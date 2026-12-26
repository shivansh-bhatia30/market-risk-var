# Market Risk: VaR & Expected Shortfall with Regulatory Backtesting

Measures the daily market risk of a ₹1 crore equal-weighted portfolio of five NSE large caps (Reliance, HDFC Bank, Infosys, ITC, L&T), 2015–2025, with five VaR models. Each model is backtested the way a bank's market-risk team and the Basel framework require.

## Models (1-day, 99% VaR; 97.5% ES)
| Model | Idea |
|---|---|
| Historical Simulation | Empirical 1st percentile of the last 500 days |
| Parametric (Normal) | μ − 2.33σ; assumes normal returns |
| EWMA / RiskMetrics | Volatility with exponentially decaying weights, λ = 0.94 |
| GARCH(1,1) with Student-t errors | Volatility clustering + fat tails; refit every 20 days |
| Monte Carlo | 10,000 draws from a multivariate normal of stock returns (uses the correlation matrix) |

Expected Shortfall (average loss beyond the VaR) is computed at 97.5%, the measure Basel's FRTB uses in place of VaR.

## Backtesting
- **Kupiec POF test:** is the number of VaR breaches consistent with 1%?
- **Christoffersen independence test:** do breaches cluster? (Clustering means the model reacts too slowly to volatility.)
- **Basel traffic light:** breaches in the last 250 days. 0–4 Green, 5–9 Yellow, 10+ Red.
- **Stress window:** breaches during the COVID crash (Feb–Apr 2020).

## Results
2,714 trading days (Jan 2015 to Dec 2025); about 2,210 days backtested after the first 500-day window.

**Returns are far from normal:** annualised volatility 16.9%, skew −1.26, excess kurtosis 17.4 (Jarque-Bera p ≈ 0).

| Model | Breaches (expected 22.1) | Kupiec p (correct count?) | Christoffersen p (no clustering?) | COVID-window breaches | Avg VaR (₹ lakh) |
|---|---|---|---|---|---|
| Historical | 22 | **0.976** | 0.018 | 7 | 2.86 |
| Parametric (Normal) | 32 | 0.048 | 0.010 | 9 | 2.38 |
| EWMA | 40 | 0.001 | **0.225** | 5 | 2.24 |
| GARCH(1,1)-t | 35 | 0.011 | **0.583** | 6 | 2.26 |
| Monte Carlo (Normal) | 32 | 0.048 | 0.010 | 9 | 2.38 |

All five models are in the Basel **green zone** over the last 250 days.

**Findings: a trade-off, not a single winner.**
- **Historical simulation** gets the *number* of breaches right (22 vs 22.1, Kupiec p = 0.98), but its breaches **cluster** (Christoffersen p = 0.02). It adapts slowly, so its misses bunch up in crises.
- **EWMA and GARCH-t** adapt quickly: their breaches are **independent** (p = 0.23 and 0.58), and they had the fewest breaches in the COVID crash (5–6 vs 7–9). But they breach **too often overall**: their average VaR is lower, so they understate risk in calm periods.
- **Parametric normal** fails both tests, which is consistent with the fat tails.
- **Monte Carlo matches parametric exactly.** Both assume normal returns, so for a linear equity portfolio, simulation adds nothing. Its value comes with non-linear positions such as options.
- **Latest 1-day risk on ₹1 crore:** historical VaR ₹2.43 lakh, GARCH-t ₹1.98 lakh, historical ES (97.5%) ₹2.58 lakh.

## Charts
![Rolling VaR vs realised returns](figures/var_backtest.png)

## Discussion and limitations
- VaR vs ES. ES is subadditive (a coherent risk measure); VaR is not.
- Square-root-of-time scaling to 10-day VaR, and why it's an approximation.
- Why a 500-day window: the trade-off between being stable and responding to new conditions.
- Limitations: linear equity-only portfolio, no FX or options, Monte Carlo assumes normality.

## Run
```
pip install pandas numpy scipy arch yfinance matplotlib
python var_backtest.py              # real data
python var_backtest.py prices.csv   # your own NSE CSV (Date + one column per stock)
python var_backtest.py --demo       # synthetic data, code check only
```
