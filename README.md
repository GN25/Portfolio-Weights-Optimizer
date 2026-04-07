# Portfolio Weights Calculator

Long-term portfolio optimization with *real-world frictions*.

Given a set of tickers and a risk score (1–10), this project:
1) recommends **target portfolio weights** (long-only, fully-invested) and
2) recommends a **rebalancing cadence** that accounts for **turnover, transaction costs, and taxes**.

If you already hold positions, pass your current weights to get more realistic “net” results.

## Quickstart (CLI)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python portfolio_optimizer.py --help
python portfolio_optimizer.py --show-plots
```

## What you get

- Efficient frontier under long-only constraints
- Correlation matrix + heatmap
- Risk-score-based portfolio selection (1 = more conservative, 10 = more aggressive)
- Transaction-cost-aware optimization (turnover away from current holdings)
- Tax-aware rebalancing cadence recommendation (tested over candidate intervals)
- CSV + PNG outputs for easy review and tracking over time

## Usage

Notes before you run it:

- Rebalance candidates are expressed in **trading days** (e.g. `21` ≈ ~1 month, `252` ≈ ~1 year).
- If you do **not** provide `--current-weights` / `--current-weights-file`, the tool assumes an **equal-weight** starting portfolio for turnover and friction estimates.

### Defaults

```bash
python portfolio_optimizer.py
```

### With custom tickers + current holdings (recommended)

```bash
python portfolio_optimizer.py \
  --tickers AAPL,MSFT,GOOGL,AMZN,TLT,GLD,VNQ,EEM \
  --current-weights AAPL:0.25,MSFT:0.20,GOOGL:0.15,AMZN:0.10,TLT:0.20,GLD:0.10 \
  --risk-score 7 \
  --lookback-years 5 \
  --risk-free-rate 0.02 \
  --max-weight 0.30 \
  --transaction-cost-bps 10 \
  --turnover-penalty 0.02 \
  --tax-rate-short-term 0.30 \
  --tax-rate-long-term 0.15 \
  --long-term-days 252 \
  --rebalance-candidates 21,63,126,252
```

### Load current weights from CSV

Provide a CSV with columns `Ticker,Weight`:

```bash
python portfolio_optimizer.py --current-weights-file path/to/weights.csv
```

### Useful flags

- `--show-plots` shows figures interactively.
- `--output-dir some_folder` changes the output location.

## Notebook workflow

Open `portfolio_optimizer.ipynb` for a section-by-section notebook version (same logic as the CLI).

## Outputs

By default, results are written to `outputs/` (override with `--output-dir`).

| File | What it contains |
| --- | --- |
| `target_weights.csv` | Target tickers and weights |
| `correlation_matrix.csv` | Return correlation matrix |
| `rebalance_backtest.csv` | Rebalancing interval scores (turnover, tx-cost drag, tax drag, utility) |
| `recommendation_summary.csv` | Headline recommendation + key metrics |
| `correlation_heatmap.png` | Correlation heatmap |
| `efficient_frontier.png` | Efficient frontier (colored by net Sharpe) |

## How it works (high level)

- Downloads adjusted close data via `yfinance`
- Uses historical daily returns to estimate expected returns and covariance
- Solves constrained optimizations via SciPy SLSQP (long-only, weights sum to 1)
- Adds a turnover-based friction term when you provide current weights
- Simulates periodic rebalancing at candidate intervals and estimates:
  - transaction-cost drag (bps per traded notional)
  - tax drag on realized gains (short/long-term split by holding days)

## Assumptions & caveats

- Expected returns use historical averages (baseline estimate, not a forecast).
- Tax logic uses average-cost and an approximate holding-period model.
- This is an educational tool, not financial advice.

## GitHub safety defaults

- `.gitignore` excludes local environments (`.venv/`), generated artifacts (`outputs/`), notebook checkpoints, and `.env` / `.env.*`.
- If you plan to publish the repo, commit notebooks without stored outputs unless you intentionally want outputs in git.
# Portfolio-Weights-Optimizer
