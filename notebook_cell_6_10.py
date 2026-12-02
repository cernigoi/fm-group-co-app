# =====================================================================================================
# PASTE INTO THE NOTEBOOK AS TWO NEW CELLS, right after the robustness cell (§6.9 b–d) and before §7.
# =====================================================================================================

# ---- Cell 1: Markdown (change the cell type to "Text" in Colab and paste the lines below without the "# ") ----
# ### 6.10 Extension: a trend filter (tested after the main results)
# An asset keeps its inverse-volatility weight only while its return over the past 12 months, **skipping the latest
# month** (months t−11 … t−1 for a decision at the end of month t), beat cash (3-month Euribor) over the same months.
# Otherwise that slice is held in cash, which earns Euribor and is traded like a money-market fund at the same
# cost per euro. The signal uses `.shift(1)` exactly like the weights, so there is no look-ahead.
# **We tested this after seeing the main results, so we report it as an extension, not as our strategy.**
# The Streamlit app uses the same function (`backtest.apply_trend_filter`, "Add trend filter").

# ---- Cell 2: Code ----
def apply_trend_filter(weights_target, returns, rf, mom_months=11, skip=1):
    """Trend filter on top of any weighting rule (same code as backtest.py in the app).

    weights_target must already be shifted (as returned by target_weights); the signal gets the same .shift(1).
    """
    growth = (1 + returns).rolling(mom_months).apply(np.prod, raw=True).shift(skip)     # months t-11 .. t-1
    cash_growth = (1 + rf).rolling(mom_months).apply(np.prod, raw=True).shift(skip)
    on = growth.gt(cash_growth, axis=0).shift(1)                 # Lecture 4: decided with data up to t-1
    on[growth.shift(1).isna().any(axis=1)] = np.nan               # not enough history for the signal yet
    w = weights_target.where(on.astype(bool), 0.0)
    w["CASH"] = 1 - w.sum(axis=1)
    w[weights_target.isna().any(axis=1) | on.isna().any(axis=1)] = np.nan
    return w


TREND = "With trend filter"
w_trend = apply_trend_filter(w_target, returns_all[assets], rf_all)
res_trend, w_hist_trend = backtest(returns_all[assets].assign(CASH=rf_all), w_trend,
                                   START_DATE, END_DATE, REBALANCE, TC_BPS)
trend = res_trend["net"].rename(TREND)

# Checks: weights valid, and no look-ahead (changing FUTURE returns must not change PAST weights)
assert np.allclose(w_hist_trend.sum(axis=1), 1) and (w_hist_trend >= -1e-12).all().all()
cut = port.index[len(port) // 2]
shocked = returns_all[assets].copy()
shocked.loc[shocked.index > cut] *= -3
w_shocked_trend = apply_trend_filter(target_weights(shocked, WEIGHT_RULE, LOOKBACK_MONTHS, FIXED_WEIGHTS),
                                     shocked, rf_all)
_, w_hist_shocked = backtest(shocked.assign(CASH=rf_all), w_shocked_trend, START_DATE, END_DATE, REBALANCE, TC_BPS)
assert np.allclose(w_hist_trend.loc[:cut], w_hist_shocked.loc[:cut]), "look-ahead detected!"

trend_table = pd.DataFrame({STRATEGY: performance(port, bench[MAIN_BENCHMARK], rf),
                            TREND: performance(trend, bench[MAIN_BENCHMARK], rf),
                            MAIN_BENCHMARK: performance(bench[MAIN_BENCHMARK], bench[MAIN_BENCHMARK], rf)})
trend_table.to_csv(f"{OUT}/table5_trend_extension.csv")
print(f"Table 5. Trend-filter extension ({TC_BPS} bps, rebalancing {REBALANCE}; alpha, beta, IR vs {MAIN_BENCHMARK})")
display(pretty(trend_table))

no_2022 = trend.index.year != 2022
print(f"Average cash: {w_hist_trend['CASH'].mean():.0%} | turnover p.a.: "
      f"{res_trend['turnover'].iloc[1:].sum() / years:.0%} | cost p.a.: {res_trend['tc'].sum() / years:.2%}")
print(f"2022: {(1 + trend.loc['2022']).prod() - 1:.1%} with the filter vs {(1 + port.loc['2022']).prod() - 1:.1%} without")
print(f"Sharpe ratio excluding 2022: {performance(trend[no_2022], bench[MAIN_BENCHMARK][no_2022], rf[no_2022])['Sharpe ratio']:.2f} "
      f"with the filter vs {performance(bench[MAIN_BENCHMARK][no_2022], bench[MAIN_BENCHMARK][no_2022], rf[no_2022])['Sharpe ratio']:.2f} "
      f"for the 60/40: the advantage comes from one year")
