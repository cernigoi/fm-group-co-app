# Risk-Balanced Portfolio – 2270 Financial Modeling, Group CO (Nova SBE)

**Live app:** https://fm-group-co-app-nctemknjzfok5fkrym66jz.streamlit.app/ · **Notebook and prospectus:** submitted on Moodle

_Free Streamlit apps sleep when unused: if the app shows "Zzzz", click "Yes, get this app back up!" and wait about 30 seconds._

Interactive companion to our investor prospectus. The app backtests a portfolio of global equities (MSCI World),
euro government bonds and gold for a cautious euro-based retail investor. It lets you change the main assumptions:

- weighting rule (inverse volatility, equal weight, fixed weights) and whether gold is included
- volatility look-back window
- rebalancing frequency (monthly, quarterly, annual, buy and hold)
- transaction cost per euro traded
- benchmark used for alpha, beta and the information ratio (60/40 Balanced or MSCI World)
- sample period
- an optional **trend filter** (extension, notebook §6.10): an asset keeps its weight only while its return over
  the past 12 months, skipping the latest month, beat cash; otherwise that slice is held in cash earning 3-month Euribor

With the default settings the app shows the numbers in our notebook and prospectus (Table 1). The calculation
functions in `backtest.py` are the same code as the notebook (sections 3, 4 and 6.10).

**Group CO:** Felipe Brandileone Gadelha · William Cernigoi · Gonçalo de Sousa Uva Vicente Simões ·
Matheus Farias Balthar · Oscar Jean Mario · Paul Nikolaus Becvar

## Data
- Prices: Yahoo Finance API (`yfinance`), monthly, split- and dividend-adjusted, in EUR
  (`IWDA.AS`, `EUNH.DE`, `4GLD.DE`).
- Risk-free rate: 3-month Euribor, ECB Data Portal API.
- `data/` holds a snapshot of the same API data (saved 30 Nov 2026). The app uses it only if the live download
  fails, and says so under the title.

## Run locally
Tested with Python 3.12, Streamlit 1.68, pandas 2.2.3, numpy 2.2.6 and yfinance 1.8.0 (the same pandas, numpy and
yfinance as the notebook's test run). `requirements.txt` gives minimum versions, so the app installs on any recent Python.
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a **public** GitHub repository, with `app.py` at the top level.
2. On share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository, branch `main` and file
   `app.py`, and in **Advanced settings** choose Python 3.12. Deploy.
3. Open the app in a private browser window, logged out, to check that it is public.

## Files
- `app.py`: the Streamlit interface
- `backtest.py`: data download, weights, trend filter, backtest and performance measures (same code as the notebook)
- `requirements.txt`: dependencies (minimum versions)
- `data/`: fallback snapshot of the API data
- `.streamlit/config.toml`: theme colour

*Educational project. Past performance is not a reliable indicator of future results. Not investment advice.*
