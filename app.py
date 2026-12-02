"""Streamlit app: Risk-Balanced Portfolio for cautious euro investors (2270 Financial Modeling, Group CO)."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import backtest as bt

st.set_page_config(page_title="Risk-Balanced Portfolio · Group CO", page_icon="📈", layout="wide")

HERE = Path(__file__).parent
DATA_START = "2009-12-01"                       # same download start as the notebook (12-month look-back + 1)
DEFAULT_START, DEFAULT_END = pd.Timestamp("2011-01-01"), pd.Timestamp("2026-10-01")
STRATEGY = "Risk-Balanced"
COLORS = {STRATEGY: "#257de0", "60/40 Balanced": "#f47230", "MSCI World": "#00b894"}
ASSET_COLORS = {"IWDA.AS": "#6a4ce2", "EUNH.DE": "#00b894", "4GLD.DE": "#f2a600", "CASH": "#9aa5b1"}
LABELS = {**bt.LABEL, "CASH": "Cash (Euribor)"}
RULES = {"Inverse volatility (our strategy)": "inverse_vol", "Equal weight (1/n)": "equal", "Fixed weights": "fixed"}
FREQS = {"Monthly": "M", "Quarterly": "Q", "Annual": "A", "Buy & hold": "none"}
PCT_ROWS = ["Annualised avg return", "Annualised volatility", "Alpha (annualised)",
            "Tracking error", "CAGR (geometric)", "Max drawdown"]


@st.cache_data(ttl=12 * 3600, show_spinner="Downloading prices from Yahoo Finance and Euribor from the ECB ...")
def load_data():
    """Live data through the last complete month; a saved snapshot of the same API data if the APIs are down."""
    first_of_this_month = pd.Timestamp.today().normalize().replace(day=1)
    try:
        prices = bt.download_prices(list(bt.ASSETS), DATA_START, first_of_this_month)   # end is exclusive
        euribor = bt.download_euribor(DATA_START)
        source = "live from the Yahoo Finance API and the ECB Data Portal API"
    except Exception as e:
        prices = pd.read_csv(HERE / "data" / "prices_monthly.csv", index_col=0, parse_dates=True)
        euribor = pd.read_csv(HERE / "data" / "euribor_3m.csv", index_col=0, parse_dates=True).iloc[:, 0]
        source = f"from the saved snapshot of the same APIs (30 Nov 2026), because the live download failed ({type(e).__name__})"
    return prices, euribor, source


def pretty(table):
    out = table.copy().astype(object)
    for row in table.index:
        out.loc[row] = ["–" if pd.isna(v) else (f"{v:.2%}" if row in PCT_ROWS else f"{v:.2f}") for v in table.loc[row]]
    return out


prices, euribor, source = load_data()
returns_all = (prices / prices.shift(1) - 1).dropna()                                  # notebook section 2
rf_all = (euribor / 100 / 12).shift(1).reindex(returns_all.index).ffill(limit=12)

# ---------------------------------------------------------------- sidebar: the assumptions the user can change
st.sidebar.header("Change the assumptions")
rule_label = st.sidebar.radio("Weighting rule", list(RULES), index=0,
                              help="Inverse volatility: weight ∝ 1/volatility over the look-back window, "
                                   "decided with data up to the previous month only.")
rule = RULES[rule_label]
include_gold = st.sidebar.checkbox("Include gold", value=True)
assets = ["IWDA.AS", "EUNH.DE"] + (["4GLD.DE"] if include_gold else [])
trend = st.sidebar.checkbox("Add trend filter (extension)", value=False,
                            help="Notebook §6.10. An asset keeps its weight only if its return over the past 12 months "
                                 "(skipping the latest month) beat cash; otherwise that slice is held in cash earning "
                                 "3-month Euribor. Decided with data up to the previous month only.")

fixed = None
lookback = 12
if rule == "inverse_vol":
    lookback = st.sidebar.slider("Volatility look-back (months)", 3, 24, 12)
elif rule == "fixed":
    st.sidebar.caption("Fixed target weights (rescaled to sum to 100 %)")
    raw = {t: st.sidebar.slider(bt.LABEL[t], 0, 100, {"IWDA.AS": 40, "EUNH.DE": 40, "4GLD.DE": 20}[t], step=5)
           for t in assets}
    if sum(raw.values()) == 0:
        st.sidebar.error("Give at least one asset a positive weight.")
        st.stop()
    fixed = {t: v / sum(raw.values()) for t, v in raw.items()}

freq_label = st.sidebar.selectbox("Rebalancing", list(FREQS), index=1,
                                  help="The benchmarks use the same rebalancing calendar and costs.")
freq = FREQS[freq_label]
tc_bps = st.sidebar.slider("Transaction cost (bps per € traded)", 0, 100, 10, step=5)
main_bench = st.sidebar.selectbox("Benchmark for alpha, beta and information ratio", list(bt.BENCHMARKS), index=0)

months = list(returns_all.index)
first_ok = lookback if rule == "inverse_vol" else 1                           # enough history for the weights
if trend:
    first_ok = max(first_ok, 12)                                              # 12 months for the trend signal
earliest = months[first_ok]
options = [m for m in months if m >= earliest]
start_default = max(DEFAULT_START, earliest)
end_default = DEFAULT_END if DEFAULT_END in options else options[-1]
start, end = st.sidebar.select_slider("Sample period", options=options, value=(start_default, end_default),
                                      format_func=lambda d: d.strftime("%b %Y"))
if (end.year - start.year) * 12 + end.month - start.month < 23:
    st.sidebar.error("Choose a sample of at least 24 months.")
    st.stop()

# ---------------------------------------------------------------- backtest (same functions as the notebook)
w_target = bt.target_weights(returns_all[assets], rule, lookback, fixed)
R = returns_all[assets]
if trend:                                                                      # notebook §6.10 extension
    w_target = bt.apply_trend_filter(w_target, returns_all[assets], rf_all)
    R = R.assign(CASH=rf_all)                                                  # cash earns 3m Euribor
res, w_hist = bt.backtest(R, w_target, start, end, freq, tc_bps)
port = res["net"].rename(STRATEGY)
bench = {}
for name, bw in bt.BENCHMARKS.items():
    bw_target = bt.target_weights(returns_all[list(bw)], "fixed", fixed_weights=bw)
    bench[name] = bt.backtest(returns_all[list(bw)], bw_target, start, end, freq, tc_bps)[0]["net"]
bench = pd.DataFrame(bench)
rf = rf_all.loc[start:end]
series = pd.concat([port, bench], axis=1)
metrics = pd.DataFrame({name: bt.performance(series[name], bench[main_bench], rf) for name in series.columns})

is_default = (rule == "inverse_vol" and include_gold and not trend and lookback == 12 and freq == "Q" and tc_bps == 10
              and main_bench == "60/40 Balanced" and start == DEFAULT_START and end == DEFAULT_END)

# ---------------------------------------------------------------- page
st.title("Risk-Balanced Portfolio for cautious euro investors")
st.markdown("**2270 Financial Modeling · Nova SBE · Group CO.** Global equities, euro government bonds and gold, "
            "weighted by inverse volatility and rebalanced quarterly. Change the assumptions in the sidebar to see how "
            "performance and the comparison with the benchmarks respond.")
st.caption(f"Data loaded {source}.")
if is_default:
    note = ("" if "snapshot" in source else
            " With live data the last digit can differ slightly if Yahoo Finance has revised prices since our run.")
    st.success("Default settings: these are the numbers in our notebook and prospectus (Table 1)." + note, icon="✅")
else:
    st.info("You changed at least one assumption. Reset the sidebar to the defaults to see the prospectus numbers.", icon="🔧")

s_m, b_m = metrics[STRATEGY], metrics[main_bench]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Average return p.a.", f"{s_m['Annualised avg return']:.1%}",
          f"{s_m['Annualised avg return'] - b_m['Annualised avg return']:+.1%} vs {main_bench}")
k2.metric("Volatility p.a.", f"{s_m['Annualised volatility']:.1%}",
          f"{s_m['Annualised volatility'] - b_m['Annualised volatility']:+.1%} vs {main_bench}", delta_color="inverse")
k3.metric("Sharpe ratio", f"{s_m['Sharpe ratio']:.2f}", f"{s_m['Sharpe ratio'] - b_m['Sharpe ratio']:+.2f} vs {main_bench}")
k4.metric("Maximum drawdown", f"{s_m['Max drawdown']:.1%}",
          f"{s_m['Max drawdown'] - b_m['Max drawdown']:+.1%} vs {main_bench}")

st.subheader(f"Growth of €1, {start:%b %Y} – {end:%b %Y} (net of {tc_bps} bps costs)")
start_point = start - pd.DateOffset(months=1)
cum = series.apply(bt.wealth_index)
cum = pd.concat([pd.DataFrame(1.0, index=[start_point], columns=cum.columns), cum])
st.line_chart(cum, color=[COLORS[c] for c in cum.columns], y_label="Value of €1")

st.subheader("Performance measures")
st.caption(f"Monthly returns in EUR, net of costs. Means ×12, volatilities ×√12. Alpha, beta, information ratio and "
           f"tracking error against {main_bench}; beta is not annualised. Risk-free rate: 3-month Euribor (ECB).")
st.dataframe(pretty(metrics), width="stretch")

tab_dd, tab_w, tab_y, tab_c, tab_m = st.tabs(["Drawdowns", "Weights", "Calendar years", "Costs and turnover",
                                               "Data and method"])
with tab_dd:
    HWM = cum.cummax()
    DD = (HWM - cum) / HWM
    st.line_chart(-DD * 100, color=[COLORS[c] for c in DD.columns], y_label="Drawdown from previous peak (%)")
with tab_w:
    st.area_chart(w_hist.rename(columns=LABELS) * 100, color=[ASSET_COLORS[t] for t in w_hist.columns],
                  y_label="Weight at the start of each month (%)", stack=True)
    st.dataframe(pd.DataFrame({"Average weight": w_hist.mean().rename(LABELS).map("{:.1%}".format)}).rename_axis("Asset"))
with tab_y:
    yearly = (1 + series).groupby(series.index.year).prod() - 1
    yearly.index = [f"{y} YTD" if (series.index.year == y).sum() < 12 else str(y) for y in yearly.index]
    yearly.index.name = "Year"
    st.bar_chart(yearly * 100, color=[COLORS[c] for c in yearly.columns], stack=False, y_label="Return (%)")
    st.dataframe(yearly.style.format("{:.1%}"), width="stretch")
with tab_c:
    years = len(res) / 12
    reb = res.iloc[1:]
    reb = reb[reb["turnover"] > 0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rebalances (after the first purchase)", f"{len(reb)}")
    c2.metric("Average turnover per rebalance", f"{reb['turnover'].mean():.1%}" if len(reb) else "–")
    c3.metric("Average cost per year", f"{res['tc'].sum() / years:.3%}")
    gross_bench = bt.backtest(returns_all[list(bt.BENCHMARKS[main_bench])],
                              bt.target_weights(returns_all[list(bt.BENCHMARKS[main_bench])], "fixed",
                                                fixed_weights=bt.BENCHMARKS[main_bench]),
                              start, end, freq, 0)[0]["net"]
    cost_table = pd.DataFrame({"Gross (no costs)": bt.performance(res["gross"], gross_bench, rf),
                               f"Net ({tc_bps} bps)": bt.performance(res["net"], bench[main_bench], rf)}).loc[
        ["Annualised avg return", "Annualised volatility", "Sharpe ratio", "Alpha (annualised)", "Information ratio"]]
    st.dataframe(pretty(cost_table), width="stretch")
with tab_m:
    st.markdown(f"""
**Data.** Monthly total-return prices in EUR, loaded {source}. Assets:
{chr(10).join(f"- `{t}`: {d}" for t, d in bt.ASSETS.items())}

**Timing.** Weights for month *t* use only returns up to month *t−1* (`.shift(1)`), so there is no look-ahead bias.

**Trend filter (optional extension, notebook §6.10).** If switched on, an asset keeps its weight only while its
return over the past 12 months, skipping the latest month, beat cash (3-month Euribor) over the same months; otherwise
that slice is held in cash, which earns Euribor and is traded like a money-market fund (same cost per € traded).
It was tested after the main results, so we report it as an extension, not as our strategy.
Between rebalancing dates the weights drift with prices. Costs = turnover × cost per € traded, subtracted from that
month's return. The first month pays for the initial purchase.

**Measures.** Sharpe = 12·mean(R − R_f) / (√12·std(R − R_f)); beta = cov(R^ex, R_b^ex)/var(R_b^ex) (not annualised);
alpha = 12·(E[R^ex] − β·E[R_b^ex]); information ratio = 12·mean(R − R_b) / (√12·std(R − R_b));
max drawdown from the high-water mark.

**Same code as the notebook.** The functions in `backtest.py` are copied unchanged from our notebook, so with the
default settings the app reproduces the prospectus numbers.

*Educational project. Past performance is not a reliable indicator of future results. Not investment advice.*
""")
    st.download_button("Download the monthly returns (CSV)", series.to_csv().encode("utf-8"),
                       file_name="monthly_returns.csv", mime="text/csv")
