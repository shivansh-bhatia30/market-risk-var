"""
Market Risk: Value-at-Risk & Expected Shortfall for an Indian equity portfolio
-------------------------------------------------------------------------------
Portfolio : equal-weighted Rs 1 crore across 5 large-cap NSE stocks (edit TICKERS)
Models    : 1-day 99% VaR via (a) Historical Simulation, (b) Parametric (Normal),
            (c) EWMA / RiskMetrics (lambda = 0.94), (d) GARCH(1,1) with Student-t errors,
            (e) Monte Carlo (multivariate normal, 10,000 paths)
            + 97.5% Expected Shortfall (the Basel FRTB measure)
Backtest  : rolling 500-day window, Kupiec POF test, Christoffersen independence test,
            Basel traffic-light zones; stress window = COVID crash (Feb-Apr 2020)

Run:  python var_backtest.py            # downloads prices from Yahoo Finance (needs internet)
      python var_backtest.py prices.csv # or use your own CSV: Date column + one column per stock
      python var_backtest.py --demo     # synthetic data, ONLY to check the code runs
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arch import arch_model

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_R, OUT_F = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(OUT_R, exist_ok=True); os.makedirs(OUT_F, exist_ok=True)

TICKERS = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS", "LT.NS"]
START, END = "2015-01-01", "2025-12-31"
NOTIONAL = 1e7                     # Rs 1 crore
ALPHA, ES_ALPHA = 0.99, 0.975
WINDOW = 500                       # ~2 trading years
GARCH_REFIT = 20                   # refit GARCH every 20 days (re-forecast daily)
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- 1. Data
def load_prices():
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        print("DEMO MODE: synthetic GARCH returns. Do NOT report these numbers.")
        n, k = 2700, len(TICKERS)
        dates = pd.bdate_range("2015-01-01", periods=n)
        corr = 0.4 * np.ones((k, k)) + 0.6 * np.eye(k)
        L = np.linalg.cholesky(corr)
        sig2, r = np.full(k, 1e-4), np.zeros((n, k))
        for t in range(n):
            z = (L @ rng.standard_t(5, k)) / np.sqrt(5 / 3)
            r[t] = np.sqrt(sig2) * z
            sig2 = 2e-6 + 0.08 * r[t] ** 2 + 0.9 * sig2
            if 1300 <= t <= 1340: r[t] *= 2.0   # a stress episode (not fed back into variance)
        return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=TICKERS), True
    if args:
        px = pd.read_csv(args[0], parse_dates=["Date"], index_col="Date").sort_index()
        return px.dropna(), False
    import yfinance as yf
    px = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    px.to_csv(os.path.join(HERE, "prices.csv"))
    return px.dropna(), False


prices, DEMO = load_prices()
rets = np.log(prices).diff().dropna()
w = np.full(rets.shape[1], 1 / rets.shape[1])
port = rets @ w                                   # daily portfolio log-return
print(f"{len(port)} trading days, {port.index[0].date()} to {port.index[-1].date()}")
print(f"Annualised vol {port.std() * np.sqrt(252):.1%}, skew {stats.skew(port):.2f}, "
      f"excess kurtosis {stats.kurtosis(port):.2f}")
jb = stats.jarque_bera(port)
print(f"Jarque-Bera p-value {jb.pvalue:.2e} -> returns {'are NOT' if jb.pvalue < 0.05 else 'may be'} normal")


# ---------------------------------------------------------------- 2. VaR models (as positive loss in Rs)
z99, zES = stats.norm.ppf(ALPHA), stats.norm.ppf(ES_ALPHA)
lam = 0.94
dates = port.index[WINDOW:]
records = []
params = None
ewma_var = port.iloc[:WINDOW].var()
for i, d in enumerate(dates):
    hist = port.iloc[i:i + WINDOW]
    R = rets.iloc[i:i + WINDOW]
    # (a) Historical simulation
    hs_var = -np.quantile(hist, 1 - ALPHA)
    hs_es = -hist[hist <= np.quantile(hist, 1 - ES_ALPHA)].mean()
    # (b) Parametric normal
    mu, sd = hist.mean(), hist.std()
    pn_var = -(mu - z99 * sd)
    pn_es = -(mu - sd * stats.norm.pdf(zES) / (1 - ES_ALPHA))
    # (c) EWMA (RiskMetrics): update with yesterday's return
    ewma_var = lam * ewma_var + (1 - lam) * port.iloc[i + WINDOW - 1] ** 2
    ew_var = z99 * np.sqrt(ewma_var)
    # (d) GARCH(1,1) with Student-t errors.
    #     Re-estimating every day is slow, so we estimate every 20 days and in between
    #     re-use those parameters to forecast tomorrow's volatility from the latest data.
    model = arch_model(hist * 100, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
    if i % GARCH_REFIT == 0:
        params = model.fit(disp="off").params
    fc = model.fix(params).forecast(horizon=1)
    sigma = np.sqrt(fc.variance.values[-1, 0])               # tomorrow's vol, in %
    nu = params["nu"]
    q_t = stats.t.ppf(1 - ALPHA, nu) * np.sqrt((nu - 2) / nu)  # standardised-t 1% quantile
    g_var = -(params["mu"] + q_t * sigma) / 100
    # (e) Monte Carlo, multivariate normal on stock-level returns
    if i % 5 == 0:   # every 5 days for speed
        sims = rng.multivariate_normal(R.mean().values, R.cov().values, 10_000) @ w
        mc_var = -np.quantile(sims, 1 - ALPHA)
    records.append([d, port.loc[d], hs_var, pn_var, ew_var, g_var, mc_var, hs_es, pn_es])

bt = pd.DataFrame(records, columns=["date", "ret", "Historical", "Parametric", "EWMA", "GARCH-t",
                                    "Monte Carlo", "ES_hist", "ES_param"]).set_index("date")
MODELS = ["Historical", "Parametric", "EWMA", "GARCH-t", "Monte Carlo"]


# ---------------------------------------------------------------- 3. Backtests
def kupiec(hits, p=1 - ALPHA):
    n, x = len(hits), hits.sum()
    pi = x / n
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    else:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - pi) - x * np.log(pi))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen(hits):
    h = hits.astype(int).values
    n00 = np.sum((h[:-1] == 0) & (h[1:] == 0)); n01 = np.sum((h[:-1] == 0) & (h[1:] == 1))
    n10 = np.sum((h[:-1] == 1) & (h[1:] == 0)); n11 = np.sum((h[:-1] == 1) & (h[1:] == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / len(h[1:])
    ll = lambda q, a, b: (a * np.log(1 - q) if q < 1 else 0) + (b * np.log(q) if q > 0 else 0)
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def basel_zone(hits):
    last = hits.iloc[-250:].sum()
    return last, "Green" if last <= 4 else ("Yellow" if last <= 9 else "Red")


stress = (bt.index >= "2020-02-15") & (bt.index <= "2020-04-30")
rows = []
for m in MODELS:
    hits = bt["ret"] < -bt[m]
    lr_k, p_k = kupiec(hits); lr_c, p_c = christoffersen(hits)
    n250, zone = basel_zone(hits)
    rows.append({"Model": m, "Exceptions": int(hits.sum()), "Expected": round(len(hits) * (1 - ALPHA), 1),
                 "Exception rate": f"{hits.mean():.2%}", "Kupiec p": round(p_k, 3),
                 "Christoffersen p": round(p_c, 3), "Last-250d exceptions": int(n250), "Basel zone": zone,
                 "Avg VaR (Rs lakh)": round(bt[m].mean() * NOTIONAL / 1e5, 2),
                 "COVID-window exceptions": int(hits[stress].sum()) if stress.any() else None})
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\n" + res.to_string(index=False))
res.to_csv(os.path.join(OUT_R, "backtest_summary.csv"), index=False)

latest = bt.iloc[-1]
snapshot = {m: round(latest[m] * NOTIONAL) for m in MODELS}
snapshot["ES_97.5_hist"] = round(latest["ES_hist"] * NOTIONAL)
snapshot["ES_97.5_param"] = round(latest["ES_param"] * NOTIONAL)
print(f"\nLatest 1-day risk on Rs 1 crore (Rs): {snapshot}")
with open(os.path.join(OUT_R, "summary.json"), "w") as f:
    json.dump({"demo_data": DEMO, "days_backtested": len(bt), "latest_var_es_rs": snapshot,
               "backtest": res.to_dict(orient="records")}, f, indent=2, default=str)

# ---------------------------------------------------------------- 4. Figures
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(bt.index, bt["ret"] * 100, lw=0.5, color="grey", label="Daily portfolio return")
for m, c in [("Historical", "#2b6cb0"), ("Parametric", "#dd6b20"), ("GARCH-t", "#2f855a")]:
    ax.plot(bt.index, -bt[m] * 100, lw=1, color=c, label=f"−VaR 99% ({m})")
hits = bt["ret"] < -bt["GARCH-t"]
ax.scatter(bt.index[hits], bt["ret"][hits] * 100, s=12, color="red", zorder=3, label="GARCH-t exceptions")
ax.set(title="Rolling 1-day 99% VaR vs realised returns" + (" [DEMO DATA]" if DEMO else ""), ylabel="%")
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(OUT_F, "var_backtest.png"), dpi=130)
print("Saved results/ and figures/")
