"""Backtest functions for the Group CO app.

target_weights, is_rebalance_month, backtest, wealth_index, max_drawdown and performance are copied
UNCHANGED from the notebook FM_Group_CO_Backtest.ipynb (sections 3 and 4), so the app and the notebook
produce the same numbers. The two download functions make exactly the same API calls as notebook section 2.
"""
import time
import numpy as np
import pandas as pd

ASSETS = {
    "IWDA.AS": "Global equity: iShares Core MSCI World UCITS ETF (Acc), Euronext Amsterdam",
    "EUNH.DE": "Euro govt bonds: iShares Core EUR Govt Bond UCITS ETF (Dist), Xetra",
    "4GLD.DE": "Gold: Xetra-Gold, physically backed gold ETC, Xetra",
}
LABEL = {"IWDA.AS": "Global equity", "EUNH.DE": "Euro govt bonds", "4GLD.DE": "Gold"}
BENCHMARKS = {
    "60/40 Balanced": {"IWDA.AS": 0.60, "EUNH.DE": 0.40},
    "MSCI World":     {"IWDA.AS": 1.00},
}


def download_prices(tickers, start, end):
    """Notebook section 2 (Lecture 3.2): monthly, split- and dividend-adjusted prices from Yahoo Finance."""
    import yfinance as yf
    for attempt in range(3):
        df = yf.download(tickers, start=start, end=end, interval="1mo", auto_adjust=True, progress=False)
        if len(df) > 0 and df["Close"].reindex(columns=tickers).notna().any().all():
            df = df["Close"][tickers]
            if df.index.tz is not None:
                df = df.tz_localize(None)
            return df
        time.sleep(3)
    raise RuntimeError("Yahoo Finance download failed")


def download_euribor(start):
    """Notebook section 2 (Lecture 3.4): 3-month Euribor (monthly average, % p.a.) from the ECB Data Portal API."""
    url = ("https://data-api.ecb.europa.eu/service/data/FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"
           f"?format=csvdata&startPeriod={pd.Timestamp(start):%Y-%m}")
    return pd.read_csv(url, index_col="TIME_PERIOD", parse_dates=True)["OBS_VALUE"]


def target_weights(returns, rule, lookback=12, fixed_weights=None):
    """Target weights for every month, decided with data up to the END of the previous month."""
    if rule == "inverse_vol":
        vol = returns.rolling(lookback).std()             # rolling window, like the rolling beta in Lecture 3
        inv_vol = 1 / vol
        w = inv_vol.div(inv_vol.sum(axis=1), axis=0)      # scale each row so the weights sum to 1
    elif rule == "equal":
        n_assets = returns.shape[1]                       # Lecture 3: the 1/n portfolio
        w = pd.DataFrame(np.ones(returns.shape) / n_assets, index=returns.index, columns=returns.columns)
    elif rule == "fixed":
        w = pd.DataFrame([fixed_weights] * len(returns), index=returns.index)[list(returns.columns)]
    else:
        raise ValueError(f"Unknown weighting rule: {rule}")
    return w.shift(1)    # Lecture 4: shift(1) -> the weights used in month t only know data up to t-1


def is_rebalance_month(date, freq):
    """True if NEW target weights start in this month (we traded at the end of the previous month)."""
    if freq == "M":
        return True
    if freq == "Q":
        return date.month in (1, 4, 7, 10)    # traded at the end of December, March, June, September
    if freq == "A":
        return date.month == 1                # traded at the end of December
    if freq == "none":
        return False                          # buy and hold
    raise ValueError(f"Unknown rebalancing frequency: {freq}")


def backtest(returns, weights_target, start, end, rebalance="Q", tc_bps=10):
    """Monthly backtest with drifting weights and transaction costs. Returns (results, start-of-month weights)."""
    R = returns.loc[start:end]
    W_target = weights_target.loc[start:end, R.columns]
    if W_target.isna().any().any():
        raise ValueError("Not enough history before the start date for the look-back window")
    n_months, n_assets = R.shape
    weights = np.zeros((n_months, n_assets))       # start-of-month weights, filled in the loop (Lecture 5 style)
    gross = np.zeros(n_months)
    turnover = np.zeros(n_months)
    w = np.zeros(n_assets)                         # we start in cash
    for t in range(n_months):
        if t == 0 or is_rebalance_month(R.index[t], rebalance):
            w_new = W_target.iloc[t].values
            turnover[t] = np.abs(w_new - w).sum()  # buys + sells as a share of the portfolio
            w = w_new
        weights[t] = w
        r = R.iloc[t].values
        gross[t] = np.dot(w, r)                    # Lecture 3: portfolio return = weights x asset returns
        w = w * (1 + r) / (1 + gross[t])           # weights drift with prices until the next rebalance
    tc = turnover * tc_bps / 10_000                # Lecture 4: cost = |change in position| x cost per trade
    results = pd.DataFrame({"gross": gross, "tc": tc, "net": gross - tc, "turnover": turnover}, index=R.index)
    return results, pd.DataFrame(weights, index=R.index, columns=R.columns)


def wealth_index(r):
    """Growth of 1. Lecture 4: cumulative log returns -> cumsum().apply(np.exp); log(1 + r) turns simple into log returns."""
    return np.log(1 + r).cumsum().apply(np.exp)


def max_drawdown(r):
    """Formula sheet: HWM_t = max P_s (s <= t), DD_t = (HWM_t - P_t) / HWM_t. Reported as a negative number."""
    P = pd.concat([pd.Series([1.0]), wealth_index(r)], ignore_index=True)   # include the starting value of 1
    HWM = P.cummax()
    DD = (HWM - P) / HWM
    return -DD.max()


def performance(p, b, rf):
    """The required measures (Lecture 3 and the formula sheet) for portfolio returns p against benchmark b."""
    ex_p, ex_b = p - rf, b - rf                         # excess returns over the risk-free rate
    beta = ex_p.cov(ex_b) / ex_b.var()                  # formula sheet: cov / var  (NOT annualised)
    alpha = ex_p.mean() - beta * ex_b.mean()            # Lecture 3: alpha = E[R_ex] - beta * E[R_M_ex]  (monthly)
    tracking_error = p - b                              # Lecture 3: the active return p - b
    if np.allclose(p.values, b.values):                 # a portfolio against itself
        alpha, beta, IR = 0.0, 1.0, np.nan
    else:
        IR = (12 * tracking_error.mean()) / (np.sqrt(12) * tracking_error.std())   # Lecture 3
    return {
        "Annualised avg return": 12 * p.mean(),
        "Annualised volatility": np.sqrt(12) * p.std(),
        "Sharpe ratio": (12 * ex_p.mean()) / (np.sqrt(12) * ex_p.std()),           # Lecture 3
        "Alpha (annualised)": 12 * alpha,               # Lecture 3: x12 annualises a monthly alpha
        "Beta": beta,
        "Information ratio": IR,
        "Tracking error": np.sqrt(12) * tracking_error.std(),
        "CAGR (geometric)": wealth_index(p).iloc[-1] ** (12 / len(p)) - 1,
        "Max drawdown": max_drawdown(p),
    }


def apply_trend_filter(weights_target, returns, rf, mom_months=11, skip=1):
    """Notebook section 6.10 (extension): trend filter on top of any weighting rule.

    An asset keeps its target weight only if its cumulative return over the past 12 months, skipping the latest
    month (months t-11..t-1 for a decision at the end of month t), beat cumulative cash (3m Euribor) over the same
    months. Otherwise its slice is held in cash ('CASH', earning Euribor, traded like a money-market fund).
    weights_target must already be shifted (as returned by target_weights); the signal gets the same .shift(1).
    """
    growth = (1 + returns).rolling(mom_months).apply(np.prod, raw=True).shift(skip)
    cash_growth = (1 + rf).rolling(mom_months).apply(np.prod, raw=True).shift(skip)
    on = growth.gt(cash_growth, axis=0).shift(1)                 # Lecture 4: decided with data up to t-1
    on[growth.shift(1).isna().any(axis=1)] = np.nan               # not enough history for the signal yet
    w = weights_target.where(on.astype(bool), 0.0)
    w["CASH"] = 1 - w.sum(axis=1)
    w[weights_target.isna().any(axis=1) | on.isna().any(axis=1)] = np.nan
    return w
