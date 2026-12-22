"""Central settings for the market & risk dashboard."""
from pathlib import Path

ASSETS = ["QQQ", "IWM", "EFA", "TLT", "GLD", "VNQ"]
BENCHMARK = "SPY"
ALL_TICKERS = ASSETS + [BENCHMARK]

ASSET_NAMES = {
    "QQQ": "Nasdaq-100",
    "IWM": "US small caps",
    "EFA": "Intl developed equities",
    "TLT": "20+yr US Treasuries",
    "GLD": "Gold",
    "VNQ": "US real estate (REITs)",
    "SPY": "S&P 500 (benchmark)",
}

START_DATE = "2016-01-01"
END_DATE = None  # None = today

TRADING_DAYS = 252

# Risk-free rate: 13-week T-bill yield from Yahoo (^IRX, quoted in annual %)
RF_TICKER = "^IRX"
RF_FALLBACK_ANNUAL = 0.02  # used if the ^IRX download fails or the user picks "constant"

# Assets usually held as a hedge against stocks. Q4's answer reports how their
# correlation with the benchmark changed in each crisis window.
HEDGE_ASSETS = ["TLT", "GLD"]

ROLLING_WINDOW = 60
STRESS_DRAWDOWN_THRESHOLD = -0.10  # SPY drawdown below this = stress day

STRESS_WINDOWS = {
    "Q4-2018 selloff": ("2018-10-01", "2018-12-24"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
}

DATA_DIR = Path(__file__).parent / "data"
CACHE_MAX_AGE_HOURS = 24

# One fixed colour per ticker, used in every chart
COLORS = {
    "SPY": "#222222",
    "QQQ": "#1f77b4",
    "IWM": "#ff7f0e",
    "EFA": "#2ca02c",
    "TLT": "#9467bd",
    "GLD": "#d4a017",
    "VNQ": "#d62728",
}
