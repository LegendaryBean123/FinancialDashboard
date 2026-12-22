# 📈 Financial Market & Risk Dashboard

[![CI](https://github.com/LegendaryBean123/FinancialDashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/LegendaryBean123/FinancialDashboard/actions/workflows/ci.yml) [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financialdashboard-jjtsqc3nqnzpk66dxp5m9a.streamlit.app/)

**An interactive dashboard that compares the return and risk of six ETFs with the S&P 500 over the past decade. Written in Python, pandas and NumPy.**

It downloads ten years of market data and works out the returns and risks of each fund. It then answers four questions an investor would ask, in plain English:

> 1. Which asset produced the highest return?
> 2. Which one experienced the worst drawdown?
> 3. Did the highest-return asset also have the best risk-adjusted performance?
> 4. How did correlations change during periods of market stress?

**▶ [Try the live dashboard](https://financialdashboard-jjtsqc3nqnzpk66dxp5m9a.streamlit.app/)**, no install needed.

![Dashboard overview](docs/screenshot-overview.jpeg)


## Table of Contents

1. [About](#about)
2. [Key Findings](#key-findings)
3. [Features](#features)
4. [Tech Stack](#tech-stack)
5. [Getting Started](#getting-started)
6. [Usage](#usage)
7. [Configuration](#configuration)
8. [Project Structure](#project-structure)
9. [Testing](#testing)
10. [Contributing](#contributing)
11. [License](#license)
12. [Support & Contact](#support--contact)

---

## About

Most people judge an investment by its return alone. That leaves out how much risk was taken to get it, and whether the investment still spread risk when markets fell.

This project shows that wider picture in one place. It tracks six funds that cover different parts of the market, and compares each with the S&P 500:

| Ticker | What it holds |
|---|---|
| **QQQ** | Nasdaq-100 (large US tech companies) |
| **IWM** | US small companies |
| **EFA** | Developed markets outside the US |
| **TLT** | Long-term US government bonds |
| **GLD** | Gold |
| **VNQ** | US real estate |
| **SPY** | S&P 500, the benchmark |

The answers are calculated from live data, so they stay current. Change the funds, dates or settings and the dashboard updates its conclusions.

---

## Key Findings

*Data from January 2016 to December 2026.*

| | Total return | Yearly return | Volatility | Sharpe ratio | Worst drawdown |
|---|---:|---:|---:|---:|---:|
| **QQQ** | **+568%** | **19.0%** | 22.6% | **0.78** | −35.1% |
| GLD | +225% | 11.4% | 16.7% | 0.59 | −34.9% |
| IWM | +179% | 9.8% | 22.7% | 0.43 | −41.1% |
| EFA | +133% | 8.0% | 17.3% | 0.40 | −34.2% |
| VNQ | +86% | 5.9% | 20.4% | 0.27 | −42.4% |
| TLT | −9% | −0.9% | 14.6% | −0.14 | **−48.4%** |
| *SPY (benchmark)* | *+332%* | *14.3%* | *17.8%* | *0.71* | *−33.7%* |

- **Highest return:** QQQ beat the S&P 500 by about 4.7 percentage points a year.
- **Worst drawdown:** TLT, a bond fund usually seen as the safe choice, fell **48%** from 2020 to 2023 as interest rates rose. That's a bigger fall than any of the stock funds had.
- **Return vs risk-adjusted return:** QQQ also had the best Sharpe ratio (return per unit of risk), so its extra volatility was paid for. Gold came second, helped by its low link to stocks.
- **Correlations under stress:** in sell-offs the funds moved more closely together, which is when spreading risk matters most. The average correlation rose from 0.34 to 0.44. Bonds protected portfolios in the 2018 and 2020 sell-offs but **stopped working as a hedge in 2022**: their correlation with stocks went from −0.50 to about 0.

---

## Features

- **Performance overview:** headline cards for best return, worst drawdown and best Sharpe ratio, plus a growth chart for every fund.
- **Risk analysis:** volatility, drawdowns (with peak, low and recovery dates), Sharpe and Sortino ratios.
- **Benchmark comparison:** beta, alpha, tracking error and relative performance against the S&P 500.
- **Correlation explorer:** heatmaps that compare calm markets with stressed markets, and rolling correlation charts with crisis periods shaded.
- **Two ways to define a crisis:**
  - known events (the 2018 sell-off, the COVID crash, the 2022 bear market)
  - a rule: any time the S&P 500 is more than X% below its peak
- **Plain-English answers:** a tab that answers the four questions, written from the current data.
- **Interactive controls:** choose funds, dates, risk-free rate, rolling window and crisis threshold.
- **Export:** download the summary table as a CSV.
- **Works offline:** a snapshot of the data is included in `data/`, and fresh downloads are saved there too, so the dashboard loads fast without re-downloading.

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.12+ |
| Data analysis | pandas, NumPy |
| Market data | yfinance (Yahoo Finance) |
| Dashboard | Streamlit |
| Charts | Plotly |
| Testing | pytest |

---

## Getting Started

### Prerequisites

- Python 3.12 or newer
- An internet connection to download up-to-date prices (the included snapshot works without one)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/LegendaryBean123/FinancialDashboard.git
cd FinancialDashboard

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate it
#    Windows:
.venv\Scripts\activate
#    macOS / Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

### Run it

```bash
streamlit run app.py
```

The dashboard opens in your browser at **http://localhost:8501**. When the saved data is more than 24 hours old, the app downloads about ten years of fresh prices, which takes a few seconds.

### Deploy your own copy

The app runs on [Streamlit Community Cloud](https://share.streamlit.io) with no changes:

1. Sign in with GitHub and click **Create app**, then choose to deploy from a GitHub repository
2. Pick this repository, branch `main` and main file `app.py`
3. Under **Advanced settings**, choose Python 3.12 or newer, then click **Deploy**

Cloud servers are sometimes blocked by Yahoo Finance. If a download fails, the app shows the saved prices in `data/` with a notice, rather than an error.

---

## Usage

### The dashboard

Open the app and use the **sidebar** to change settings. Every chart and answer updates straight away.

| Tab | What you'll see |
|---|---|
| **Overview** | Headline cards, cumulative growth chart, full summary table |
| **Risk** | Drawdown chart, risk-vs-return bubble chart, rolling volatility |
| **Benchmark** | Beta, alpha and tracking error vs the S&P 500, rolling beta |
| **Correlations** | Calm vs stress heatmaps, correlation in each crisis, rolling correlation |
| **Answers** | The four questions answered in plain English |

### Using the analysis in your own code

The calculations don't depend on the dashboard, so you can use them from a script or notebook:

```python
import data, metrics

prices  = data.load_prices(["QQQ", "TLT", "SPY"])
returns = metrics.daily_returns(prices)
rf      = data.load_risk_free(returns.index)

summary = metrics.summary_table(returns, rf, bench="SPY")
print(summary[["CAGR", "Volatility", "Sharpe", "Max drawdown"]])
```

Pass `start="2010-01-01"` (or any date) to `load_prices` for a different range. Dates before 2016 work too: the saved data is extended back the first time, then reused.

---

## Configuration

**No API keys or accounts are needed.** Market data comes from Yahoo Finance's free public data.

Defaults are in [`config.py`](config.py). Most of them can also be changed from the dashboard sidebar.

| Setting | Default | What it controls |
|---|---|---|
| `ASSETS` | QQQ, IWM, EFA, TLT, GLD, VNQ | Funds to analyse |
| `BENCHMARK` | SPY | What each fund is compared against |
| `START_DATE` | 2016-01-01 | Start of the price history |
| `RF_TICKER` | ^IRX | Risk-free rate source (13-week US Treasury bill) |
| `RF_FALLBACK_ANNUAL` | 2% | Rate used if the Treasury data can't be downloaded |
| `HEDGE_ASSETS` | TLT, GLD | Funds whose crisis-by-crisis correlation with the benchmark is spelled out in the Answers tab |
| `ROLLING_WINDOW` | 60 days | Window for rolling volatility, beta and correlation |
| `STRESS_DRAWDOWN_THRESHOLD` | −10% | How far the S&P 500 must fall to count as "stress" |
| `STRESS_WINDOWS` | 2018, 2020, 2022 | Named crisis periods |
| `CACHE_MAX_AGE_HOURS` | 24 | How long saved data is kept before re-downloading |

To analyse different funds, edit `ASSETS` in `config.py` and click **Refresh data** in the sidebar.

---

## Project Structure

```
├── app.py            # The dashboard (layout, charts, controls)
├── config.py         # All settings in one place
├── data.py           # Downloads and caches market data
├── metrics.py        # Return and risk calculations
├── stress.py         # Crisis detection and correlation comparison
├── insights.py       # Writes the plain-English answers
├── tests/            # Automated tests (run by CI on every push)
├── data/             # Saved price data (a snapshot is included so the app works offline)
├── .github/workflows/ci.yml  # Lint + tests on GitHub Actions
├── pyproject.toml    # pytest and ruff settings
└── requirements.txt
```

The calculations (`metrics.py`, `stress.py`) are kept separate from the dashboard (`app.py`). That keeps them easy to test and to reuse in other projects.

---

## Testing

```bash
python -m pytest        # run the tests
python -m ruff check .  # lint (pip install ruff first)
```

| File | What it checks |
|---|---|
| `tests/test_metrics.py` | Each return and risk calculation against small series with known answers. For example, a price that halves and then recovers must show a −50% drawdown |
| `tests/test_stress.py` | Crisis masks, calm vs stress correlations and the per-window comparison |
| `tests/test_insights.py` | The wording of the four plain-English answers |
| `tests/test_data.py` | Caching, refresh and the risk-free fallback, with the download replaced so no network is needed |
| `tests/test_app.py` | Runs the whole dashboard with Streamlit's `AppTest` on the saved data and checks each tab and control works |

The results were also checked against real market history, such as the S&P 500's roughly −34% fall during the COVID crash.

**Continuous integration:** every push and pull request runs the linter and the full test suite on Python 3.12 and 3.14 with [GitHub Actions](.github/workflows/ci.yml).

---

## Contributing

Contributions are welcome. To suggest a change:

1. **Fork** the repository and create a branch: `git checkout -b feature/your-idea`
2. **Make your change**, keeping to the existing style:
   - Put calculations in `metrics.py` or `stress.py`, not in `app.py`
   - Give new functions a short docstring
   - Add a test in `tests/` for any new calculation
3. **Run the tests** with `python -m pytest` and the linter with `python -m ruff check .`, and make sure both pass (CI runs them too)
4. **Open a pull request** describing what you changed and why

For larger changes, please open an issue first so we can discuss the approach.

---

## License

This project is released under the **MIT License**. You're free to use, change and share it, with attribution. See the [LICENSE](LICENSE) file for the full text.

> *This project is for education and portfolio purposes only and is not financial advice.*

---

## Support & Contact

- **Bugs and feature requests:** [open an issue](https://github.com/LegendaryBean123/FinancialDashboard/issues)
- **Questions and ideas:** [GitHub Discussions](https://github.com/LegendaryBean123/FinancialDashboard/discussions)
- **Contact:** [GitHub](https://github.com/LegendaryBean123)
