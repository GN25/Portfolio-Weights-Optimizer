from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "V", "PG", "KO",
    "XOM", "CVX", "JNJ", "UNH", "HD", "COST", "PEP", "DIS", "NKE", "ADBE",
]


@dataclass
class RiskProfile:
    score: int
    risk_norm: float
    target_frontier_quantile: float
    target_vol_hint: float
    risk_aversion: float


@dataclass
class Paths:
    weights_csv: str
    corr_csv: str
    rebalance_csv: str
    corr_png: str
    frontier_png: str
    summary_csv: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-term portfolio optimizer with efficient frontier.")
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_TICKERS),
        help="Comma-separated tickers (example: AAPL,MSFT,TLT,GLD).",
    )
    parser.add_argument("--lookback-years", type=int, default=5)
    parser.add_argument("--risk-score", type=int, default=6, help="Integer from 1 (low risk) to 10 (high risk).")
    parser.add_argument("--risk-free-rate", type=float, default=0.02, help="Annual risk-free rate (for Sharpe).")
    parser.add_argument("--max-weight", type=float, default=0.25, help="Per-asset max allocation cap.")
    parser.add_argument(
        "--current-weights",
        type=str,
        default="",
        help="Optional comma-separated ticker:weight pairs (example: AAPL:0.2,MSFT:0.1).",
    )
    parser.add_argument(
        "--current-weights-file",
        type=str,
        default="",
        help="Optional CSV with columns Ticker,Weight for current holdings.",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=10.0,
        help="Round-trip trading cost assumption in basis points per traded notional.",
    )
    parser.add_argument(
        "--turnover-penalty",
        type=float,
        default=0.02,
        help="Additional optimizer penalty multiplier for turnover away from current weights.",
    )
    parser.add_argument(
        "--tax-rate-short-term",
        type=float,
        default=0.30,
        help="Tax rate applied to realized short-term gains during rebalancing.",
    )
    parser.add_argument(
        "--tax-rate-long-term",
        type=float,
        default=0.15,
        help="Tax rate applied to realized long-term gains during rebalancing.",
    )
    parser.add_argument(
        "--long-term-days",
        type=int,
        default=252,
        help="Holding-period threshold (trading days) used to classify long-term gains.",
    )
    parser.add_argument("--corr-threshold", type=float, default=0.85, help="Alert threshold for absolute correlations.")
    parser.add_argument("--frontier-points", type=int, default=70)
    parser.add_argument(
        "--rebalance-candidates",
        type=str,
        default="21,63,126,252",
        help="Comma-separated trading-day candidates for rebalance cadence.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively.")
    return parser.parse_args()


def parse_ticker_list(raw: str) -> list[str]:
    tickers = sorted({token.strip().upper() for token in raw.split(",") if token.strip()})
    if len(tickers) < 2:
        raise ValueError("Please provide at least two tickers.")
    return tickers


def parse_interval_list(raw: str) -> list[int]:
    values = sorted({int(token.strip()) for token in raw.split(",") if token.strip()})
    if not values or any(v <= 0 for v in values):
        raise ValueError("Rebalance candidates must be positive integers.")
    return values


def normalize_weights(raw_weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(raw_weights, dtype=float), 0.0, None)
    total = float(clipped.sum())
    if total <= 0:
        return np.repeat(1.0 / len(clipped), len(clipped))
    return clipped / total


def parse_current_weights_string(raw: str) -> dict[str, float]:
    mapping: dict[str, float] = {}
    if not raw.strip():
        return mapping

    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(
                "Invalid --current-weights format. Use ticker:weight pairs, for example AAPL:0.2,MSFT:0.1"
            )

        ticker, value_str = token.split(":", 1)
        ticker = ticker.strip().upper()
        value = float(value_str.strip())
        if value < 0:
            raise ValueError("Current weights must be non-negative.")
        mapping[ticker] = value

    return mapping


def load_current_weights_from_file(path: str) -> dict[str, float]:
    if not path:
        return {}

    df = pd.read_csv(path)
    required_cols = {"Ticker", "Weight"}
    if not required_cols.issubset(df.columns):
        raise ValueError("Current weights file must contain columns: Ticker, Weight")

    mapping: dict[str, float] = {}
    for _, row in df.iterrows():
        ticker = str(row["Ticker"]).strip().upper()
        weight = float(row["Weight"])
        if weight < 0:
            raise ValueError("Current weights from file must be non-negative.")
        mapping[ticker] = weight
    return mapping


def resolve_current_weights(assets: list[str], raw_weights: str, weights_file: str) -> np.ndarray:
    mapping: dict[str, float] = {}
    file_weights = load_current_weights_from_file(weights_file)
    cli_weights = parse_current_weights_string(raw_weights)
    mapping.update(file_weights)
    mapping.update(cli_weights)

    if not mapping:
        return np.repeat(1.0 / len(assets), len(assets))

    vector = np.array([mapping.get(asset, 0.0) for asset in assets], dtype=float)
    return normalize_weights(vector)


def get_date_window(lookback_years: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=lookback_years)
    return start, end


def download_adjusted_close(tickers: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise ValueError("No market data returned. Verify ticker symbols or date range.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        else:
            prices = raw.xs("Close", axis=1, level=0, drop_level=True)
    else:
        if "Close" in raw.columns:
            prices = raw[["Close"]].copy()
            prices.columns = [tickers[0]]
        else:
            prices = raw.copy()
            prices.columns = [tickers[0]]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.dropna(axis=1, how="all")
    return prices.sort_index()


def clean_prices_and_compute_returns(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    min_required = int(0.95 * len(prices))
    prices_clean = prices.copy().ffill()
    prices_clean = prices_clean.dropna(axis=1, thresh=min_required)
    prices_clean = prices_clean.dropna(how="all")

    returns = prices_clean.pct_change().dropna(how="all")
    returns = returns.fillna(0.0)

    exp_returns = returns.mean() * TRADING_DAYS
    sample_cov = returns.cov() * TRADING_DAYS

    if len(exp_returns) < 2:
        raise ValueError("Not enough valid assets after cleaning. Try more tickers.")

    return prices_clean, returns, exp_returns, sample_cov


def project_covariance_to_psd(cov: pd.DataFrame, min_eigenvalue: float = 1e-8) -> pd.DataFrame:
    eigvals, eigvecs = np.linalg.eigh(cov.values)
    eigvals = np.clip(eigvals, min_eigenvalue, None)
    cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    cov_psd = (cov_psd + cov_psd.T) / 2
    return pd.DataFrame(cov_psd, index=cov.index, columns=cov.columns)


def find_high_correlation_pairs(corr: pd.DataFrame, threshold: float) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = float(corr.iloc[i, j])
            if abs(value) >= threshold:
                pairs.append((cols[i], cols[j], value))
    return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)


def suggest_diversifiers(
    selected_tickers: list[str],
    selected_returns: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    top_n: int = 3,
) -> pd.Series:
    candidate_universe = [
        "TLT", "IEF", "SHY", "GLD", "SLV", "VNQ", "DBC", "EEM", "EFA", "BND", "LQD", "TIP",
    ]
    candidates = [ticker for ticker in candidate_universe if ticker not in selected_tickers]
    if not candidates:
        return pd.Series(dtype=float)

    try:
        extra_prices = download_adjusted_close(candidates, start, end)
        extra_returns = extra_prices.pct_change().dropna(how="all")
        portfolio_proxy = selected_returns.mean(axis=1).rename("portfolio_proxy")
        merged = pd.concat([portfolio_proxy, extra_returns], axis=1).dropna()
        if merged.empty:
            return pd.Series(dtype=float)

        proxy = merged["portfolio_proxy"]
        candidate_rets = merged.drop(columns=["portfolio_proxy"])
        avg_abs_corr = candidate_rets.corrwith(proxy).abs().sort_values()
        return avg_abs_corr.head(top_n)
    except Exception:
        return pd.Series(dtype=float)


def map_risk_score(score: int) -> RiskProfile:
    if not (1 <= score <= 10):
        raise ValueError("risk-score must be from 1 to 10.")
    risk_norm = (score - 1) / 9
    return RiskProfile(
        score=score,
        risk_norm=risk_norm,
        target_frontier_quantile=0.10 + 0.80 * risk_norm,
        target_vol_hint=0.07 + 0.18 * risk_norm,
        risk_aversion=10.0 - 8.0 * risk_norm,
    )


def portfolio_performance(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> tuple[float, float, float]:
    expected_return = float(weights @ mu)
    volatility = float(np.sqrt(weights @ cov @ weights))
    sharpe = (expected_return - rf) / volatility if volatility > 0 else np.nan
    return expected_return, volatility, sharpe


def build_constraints(mu: np.ndarray, target_return: float | None = None) -> list[dict]:
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None:
        constraints.append({"type": "eq", "fun": lambda w, tr=target_return: float(w @ mu) - tr})
    return constraints


def solve_min_variance(
    mu: np.ndarray,
    cov: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    current_weights: np.ndarray,
    transaction_cost_rate: float,
    turnover_penalty: float,
    target_return: float | None = None,
):
    n_assets = len(mu)
    x0 = np.repeat(1.0 / n_assets, n_assets)

    def objective(weights: np.ndarray) -> float:
        variance = float(weights @ cov @ weights)
        turnover = float(np.abs(weights - current_weights).sum())
        frictions = transaction_cost_rate * turnover
        return variance + frictions + turnover_penalty * turnover

    result = minimize(
        fun=objective,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=build_constraints(mu, target_return),
    )
    return result


def solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    bounds: tuple[tuple[float, float], ...],
    current_weights: np.ndarray,
    transaction_cost_rate: float,
    turnover_penalty: float,
):
    n_assets = len(mu)
    x0 = np.repeat(1.0 / n_assets, n_assets)

    def objective(weights: np.ndarray) -> float:
        ret, vol, _ = portfolio_performance(weights, mu, cov, rf)
        turnover = float(np.abs(weights - current_weights).sum())
        friction_drag = transaction_cost_rate * turnover
        if vol <= 0:
            return 1e6
        net_sharpe = (ret - friction_drag - rf) / vol
        return -net_sharpe + turnover_penalty * turnover

    result = minimize(
        fun=objective,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=build_constraints(mu),
    )
    return result


def compute_efficient_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    bounds: tuple[tuple[float, float], ...],
    current_weights: np.ndarray,
    transaction_cost_rate: float,
    turnover_penalty: float,
    points: int,
) -> pd.DataFrame:
    target_returns = np.linspace(float(mu.min()), float(mu.max()), points)
    rows = []

    for target_ret in target_returns:
        result = solve_min_variance(
            mu,
            cov,
            bounds,
            current_weights=current_weights,
            transaction_cost_rate=transaction_cost_rate,
            turnover_penalty=turnover_penalty,
            target_return=target_ret,
        )
        if not result.success:
            continue
        weights = np.clip(result.x, 0, 1)
        weights = weights / weights.sum()
        ret, vol, sharpe = portfolio_performance(weights, mu, cov, rf)
        turnover = float(np.abs(weights - current_weights).sum())
        est_cost_drag = transaction_cost_rate * turnover
        net_return = ret - est_cost_drag
        net_sharpe = (net_return - rf) / vol if vol > 0 else np.nan
        rows.append(
            {
                "target_return": target_ret,
                "return": ret,
                "volatility": vol,
                "sharpe": sharpe,
                "turnover": turnover,
                "est_cost_drag": est_cost_drag,
                "net_return": net_return,
                "net_sharpe": net_sharpe,
                "weights": weights,
            }
        )

    frontier = pd.DataFrame(rows)
    if frontier.empty:
        return frontier
    return frontier.sort_values("volatility").reset_index(drop=True)


def simulate_periodic_rebalance(
    price_matrix: pd.DataFrame,
    return_matrix: pd.DataFrame,
    target_w: np.ndarray,
    interval_days: int,
    transaction_cost_rate: float,
    tax_rate_short_term: float,
    tax_rate_long_term: float,
    long_term_days: int,
) -> tuple[pd.Series, float, float, float]:
    if len(return_matrix) < 2:
        return pd.Series(dtype=float), 0.0, 0.0, 0.0

    prices = price_matrix.loc[return_matrix.index].to_numpy(dtype=float)
    target_weights = normalize_weights(target_w)

    n_assets = len(target_weights)
    start_prices = np.clip(prices[0], 1e-8, None)

    shares = target_weights / start_prices
    cash = 0.0
    cost_basis = start_prices.copy()
    holding_days = np.zeros(n_assets, dtype=float)

    prev_value = float(np.dot(shares, start_prices) + cash)
    output_index: list[pd.Timestamp] = []
    portfolio_returns: list[float] = []

    turnover_events = []
    transaction_drag_events = []
    tax_drag_events = []
    day_counter = 0

    for step in range(1, len(return_matrix)):
        current_prices = np.clip(prices[step], 1e-8, None)
        holding_days += 1.0

        value_before_rebalance = float(np.dot(shares, current_prices) + cash)
        daily_return = (value_before_rebalance / prev_value - 1.0) if prev_value > 0 else 0.0

        day_counter += 1
        if day_counter >= interval_days and value_before_rebalance > 0:
            asset_values = shares * current_prices
            total_value = float(asset_values.sum() + cash)
            target_values = target_weights * total_value
            deltas = target_values - asset_values

            turnover = float(np.abs(deltas).sum() / max(total_value, 1e-12))
            transaction_cost_paid = 0.0
            tax_paid = 0.0

            # Execute sells first to free cash and realize gains for tax accounting.
            for idx in np.where(deltas < 0)[0]:
                sell_value = min(float(-deltas[idx]), float(shares[idx] * current_prices[idx]))
                if sell_value <= 0:
                    continue

                sell_shares = sell_value / current_prices[idx]
                realized_gain = max(0.0, (current_prices[idx] - cost_basis[idx]) * sell_shares)
                applied_tax_rate = tax_rate_long_term if holding_days[idx] >= long_term_days else tax_rate_short_term
                taxes = realized_gain * applied_tax_rate
                commission = sell_value * transaction_cost_rate

                shares[idx] -= sell_shares
                if shares[idx] < 1e-12:
                    shares[idx] = 0.0
                    cost_basis[idx] = current_prices[idx]
                    holding_days[idx] = 0.0

                cash += sell_value - commission - taxes
                transaction_cost_paid += commission
                tax_paid += taxes

            # Reinvest cash into underweight assets after accounting for costs/taxes.
            for idx in np.where(deltas > 0)[0]:
                desired_buy_value = float(deltas[idx])
                if desired_buy_value <= 0 or cash <= 1e-12:
                    continue

                max_gross_spend = desired_buy_value / max(1.0 - transaction_cost_rate, 1e-12)
                gross_spend = min(cash, max_gross_spend)
                if gross_spend <= 0:
                    continue

                commission = gross_spend * transaction_cost_rate
                buy_value = gross_spend - commission
                buy_shares = buy_value / current_prices[idx]

                prev_shares = shares[idx]
                total_shares = prev_shares + buy_shares
                if total_shares > 0:
                    cost_basis[idx] = (cost_basis[idx] * prev_shares + current_prices[idx] * buy_shares) / total_shares
                    holding_days[idx] = (holding_days[idx] * prev_shares + 0.0 * buy_shares) / total_shares

                shares[idx] = total_shares
                cash -= gross_spend
                transaction_cost_paid += commission

            value_after_rebalance = float(np.dot(shares, current_prices) + cash)
            daily_return = (value_after_rebalance / prev_value - 1.0) if prev_value > 0 else 0.0
            prev_value = value_after_rebalance

            turnover_events.append(turnover)
            transaction_drag_events.append(transaction_cost_paid / max(total_value, 1e-12))
            tax_drag_events.append(tax_paid / max(total_value, 1e-12))
            day_counter = 0
        else:
            prev_value = value_before_rebalance

        output_index.append(return_matrix.index[step])
        portfolio_returns.append(daily_return)

    returns_series = pd.Series(portfolio_returns, index=output_index, name=f"rebalance_{interval_days}")
    avg_turnover = float(np.mean(turnover_events)) if turnover_events else 0.0
    avg_transaction_drag = float(np.mean(transaction_drag_events)) if transaction_drag_events else 0.0
    avg_tax_drag = float(np.mean(tax_drag_events)) if tax_drag_events else 0.0
    return returns_series, avg_turnover, avg_transaction_drag, avg_tax_drag


def interval_to_label(days: int) -> str:
    if days < 42:
        return f"{days} trading days (~1 month)"
    if days < 252:
        months = round(days / 21)
        return f"{days} trading days (~{months} months)"
    years = days / 252
    return f"{days} trading days (~{years:.1f} years)"


def evaluate_rebalancing(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    target_weights: np.ndarray,
    risk_profile: RiskProfile,
    rf: float,
    candidates: list[int],
    transaction_cost_rate: float,
    tax_rate_short_term: float,
    tax_rate_long_term: float,
    long_term_days: int,
) -> tuple[pd.DataFrame, pd.Series]:
    reference_returns = returns.dot(target_weights)
    rows = []

    for interval in candidates:
        strategy_returns, avg_turnover, avg_tx_drag, avg_tax_drag = simulate_periodic_rebalance(
            prices,
            returns,
            target_weights,
            interval,
            transaction_cost_rate,
            tax_rate_short_term,
            tax_rate_long_term,
            long_term_days,
        )

        if strategy_returns.empty:
            continue

        aligned_reference = reference_returns.reindex(strategy_returns.index).fillna(0.0)
        ann_ret = float(strategy_returns.mean() * TRADING_DAYS)
        ann_vol = float(strategy_returns.std() * np.sqrt(TRADING_DAYS))
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan
        tracking_error = float((strategy_returns - aligned_reference).std() * np.sqrt(TRADING_DAYS))

        annualized_friction_drag = (avg_tx_drag + avg_tax_drag) * (TRADING_DAYS / max(interval, 1))
        net_ann_return = ann_ret - annualized_friction_drag
        sharpe_for_utility = float(np.nan_to_num(sharpe, nan=-10.0))
        tracking_for_utility = float(np.nan_to_num(tracking_error, nan=0.0))

        utility = (
            (0.55 + 0.20 * risk_profile.risk_norm) * sharpe_for_utility
            - (0.35 - 0.15 * risk_profile.risk_norm) * tracking_for_utility
            - (0.10 + 0.15 * (1 - risk_profile.risk_norm)) * avg_turnover
            - (0.12 + 0.12 * (1 - risk_profile.risk_norm)) * avg_tx_drag
            - (0.25 + 0.15 * (1 - risk_profile.risk_norm)) * avg_tax_drag
        )

        rows.append(
            {
                "IntervalDays": interval,
                "IntervalLabel": interval_to_label(interval),
                "AnnReturn": ann_ret,
                "NetAnnReturnAfterFrictions": net_ann_return,
                "AnnVol": ann_vol,
                "Sharpe": sharpe,
                "TrackingError": tracking_error,
                "AvgTurnover": avg_turnover,
                "AvgTransactionCostDrag": avg_tx_drag,
                "AvgTaxDrag": avg_tax_drag,
                "AnnualizedFrictionDrag": annualized_friction_drag,
                "UtilityScore": utility,
            }
        )

    if not rows:
        raise RuntimeError("Rebalancing evaluation failed. Please check candidate intervals and data quality.")

    rebalance_df = pd.DataFrame(rows).sort_values("UtilityScore", ascending=False).reset_index(drop=True)
    recommendation = rebalance_df.iloc[0]
    return rebalance_df, recommendation


def build_output_paths(output_dir: str) -> Paths:
    os.makedirs(output_dir, exist_ok=True)
    return Paths(
        weights_csv=os.path.join(output_dir, "target_weights.csv"),
        corr_csv=os.path.join(output_dir, "correlation_matrix.csv"),
        rebalance_csv=os.path.join(output_dir, "rebalance_backtest.csv"),
        corr_png=os.path.join(output_dir, "correlation_heatmap.png"),
        frontier_png=os.path.join(output_dir, "efficient_frontier.png"),
        summary_csv=os.path.join(output_dir, "recommendation_summary.csv"),
    )


def main() -> int:
    args = parse_args()
    sns.set_context("talk")
    plt.style.use("seaborn-v0_8-whitegrid")

    tickers = parse_ticker_list(args.tickers)
    rebalance_candidates = parse_interval_list(args.rebalance_candidates)
    profile = map_risk_score(int(args.risk_score))

    start_date, end_date = get_date_window(args.lookback_years)
    prices = download_adjusted_close(tickers, start_date, end_date)
    prices_clean, returns, exp_returns, sample_cov = clean_prices_and_compute_returns(prices)

    corr_matrix = returns.corr()
    cov_matrix = project_covariance_to_psd(sample_cov)
    high_corr_pairs = find_high_correlation_pairs(corr_matrix, args.corr_threshold)
    diversifier_suggestions = suggest_diversifiers(tickers, returns, start_date, end_date)

    assets = exp_returns.index.tolist()
    mu = exp_returns.loc[assets].to_numpy()
    cov = cov_matrix.loc[assets, assets].to_numpy()

    rf = float(args.risk_free_rate)
    transaction_cost_rate = max(float(args.transaction_cost_bps), 0.0) / 10000.0
    turnover_penalty = max(float(args.turnover_penalty), 0.0)

    if not (0.0 <= float(args.tax_rate_short_term) <= 1.0):
        raise ValueError("--tax-rate-short-term must be between 0 and 1.")
    if not (0.0 <= float(args.tax_rate_long_term) <= 1.0):
        raise ValueError("--tax-rate-long-term must be between 0 and 1.")
    if int(args.long_term_days) <= 0:
        raise ValueError("--long-term-days must be a positive integer.")

    current_weights = resolve_current_weights(assets, args.current_weights, args.current_weights_file)
    prices_for_backtest = prices_clean.loc[returns.index, assets].copy()

    upper_bound = max(float(args.max_weight), min(1.0, 1.0 / len(assets) + 0.05))
    bounds = tuple((0.0, upper_bound) for _ in assets)

    min_var_res = solve_min_variance(
        mu,
        cov,
        bounds,
        current_weights=current_weights,
        transaction_cost_rate=transaction_cost_rate,
        turnover_penalty=turnover_penalty,
    )
    max_sharpe_res = solve_max_sharpe(
        mu,
        cov,
        rf,
        bounds,
        current_weights=current_weights,
        transaction_cost_rate=transaction_cost_rate,
        turnover_penalty=turnover_penalty,
    )
    frontier = compute_efficient_frontier(
        mu,
        cov,
        rf,
        bounds,
        current_weights=current_weights,
        transaction_cost_rate=transaction_cost_rate,
        turnover_penalty=turnover_penalty,
        points=int(args.frontier_points),
    )

    if not min_var_res.success:
        raise RuntimeError(f"Minimum variance optimization failed: {min_var_res.message}")
    if not max_sharpe_res.success:
        raise RuntimeError(f"Maximum Sharpe optimization failed: {max_sharpe_res.message}")
    if frontier.empty:
        raise RuntimeError("Efficient frontier generation failed. Try lowering max-weight or changing tickers.")

    risk_idx = int(round(profile.target_frontier_quantile * (len(frontier) - 1)))
    risk_idx = min(max(risk_idx, 0), len(frontier) - 1)
    target_row = frontier.iloc[risk_idx]
    target_weights = np.array(target_row["weights"], dtype=float)

    weights_df = pd.DataFrame({"Ticker": assets, "Weight": target_weights}).sort_values("Weight", ascending=False)
    weights_df["WeightPct"] = (weights_df["Weight"] * 100).round(2)

    target_ret, target_vol, target_sharpe = portfolio_performance(target_weights, mu, cov, rf)
    target_turnover = float(np.abs(target_weights - current_weights).sum())
    target_entry_cost = target_turnover * transaction_cost_rate
    target_net_ret = target_ret - target_entry_cost
    target_net_sharpe = (target_net_ret - rf) / target_vol if target_vol > 0 else np.nan

    rebalance_df, recommendation = evaluate_rebalancing(
        prices_for_backtest,
        returns[assets],
        target_weights,
        profile,
        rf,
        rebalance_candidates,
        transaction_cost_rate,
        float(args.tax_rate_short_term),
        float(args.tax_rate_long_term),
        int(args.long_term_days),
    )

    fig_corr, ax_corr = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr_matrix,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"label": "Correlation"},
        ax=ax_corr,
    )
    ax_corr.set_title("Asset Return Correlation Heatmap")
    plt.tight_layout()

    fig_frontier, ax_frontier = plt.subplots(figsize=(12, 8))
    scatter = ax_frontier.scatter(
        frontier["volatility"],
        frontier["return"],
        c=frontier["net_sharpe"],
        cmap="viridis",
        s=45,
        alpha=0.85,
    )
    fig_frontier.colorbar(scatter, ax=ax_frontier, label="Net Sharpe (after est. trading costs)")

    min_idx = int(frontier["volatility"].idxmin())
    max_sharpe_idx = int(frontier["net_sharpe"].idxmax())
    ax_frontier.scatter(frontier.loc[min_idx, "volatility"], frontier.loc[min_idx, "return"], marker="*", s=280, color="red", label="Min Variance")
    ax_frontier.scatter(frontier.loc[max_sharpe_idx, "volatility"], frontier.loc[max_sharpe_idx, "return"], marker="*", s=280, color="orange", label="Max Sharpe")
    ax_frontier.scatter(target_row["volatility"], target_row["return"], marker="D", s=180, color="blue", label=f"Risk-Selected ({profile.score}/10)")
    ax_frontier.set_title("Efficient Frontier")
    ax_frontier.set_xlabel("Annualized Volatility")
    ax_frontier.set_ylabel("Annualized Expected Return")
    ax_frontier.legend()
    plt.tight_layout()

    paths = build_output_paths(args.output_dir)
    weights_df[["Ticker", "Weight"]].to_csv(paths.weights_csv, index=False)
    corr_matrix.to_csv(paths.corr_csv)
    rebalance_df.to_csv(paths.rebalance_csv, index=False)
    fig_corr.savefig(paths.corr_png, dpi=150, bbox_inches="tight")
    fig_frontier.savefig(paths.frontier_png, dpi=150, bbox_inches="tight")

    summary_df = pd.DataFrame(
        [
            {"Metric": "Risk Score", "Value": f"{profile.score}/10"},
            {"Metric": "Tickers Used", "Value": str(len(assets))},
            {"Metric": "Expected Annual Return (Gross)", "Value": f"{target_ret:.2%}"},
            {"Metric": "Expected Annual Return (Net Entry Cost)", "Value": f"{target_net_ret:.2%}"},
            {"Metric": "Expected Annual Volatility", "Value": f"{target_vol:.2%}"},
            {"Metric": "Expected Sharpe (Gross)", "Value": f"{target_sharpe:.3f}"},
            {"Metric": "Expected Sharpe (Net Entry Cost)", "Value": f"{target_net_sharpe:.3f}"},
            {"Metric": "Estimated Entry Turnover", "Value": f"{target_turnover:.2%}"},
            {"Metric": "Estimated Entry Cost", "Value": f"{target_entry_cost:.2%}"},
            {"Metric": "Transaction Cost Assumption", "Value": f"{float(args.transaction_cost_bps):.1f} bps"},
            {"Metric": "Tax Rate Short-Term", "Value": f"{float(args.tax_rate_short_term):.1%}"},
            {"Metric": "Tax Rate Long-Term", "Value": f"{float(args.tax_rate_long_term):.1%}"},
            {
                "Metric": "Recommended Cadence Annual Friction Drag",
                "Value": f"{float(recommendation['AnnualizedFrictionDrag']):.2%}",
            },
            {"Metric": "Recommended Rebalancing", "Value": str(recommendation["IntervalLabel"])},
        ]
    )
    summary_df.to_csv(paths.summary_csv, index=False)

    print("Portfolio optimization completed.\n")
    print(f"Date window: {start_date.date()} -> {end_date.date()}")
    print(f"Tickers selected ({len(tickers)}): {tickers}")
    print(f"Assets used after cleaning ({len(assets)}): {assets}")
    print(f"Risk score: {profile.score}/10")
    print(f"Expected annual return (gross): {target_ret:.2%}")
    print(f"Expected annual return (net entry cost): {target_net_ret:.2%}")
    print(f"Expected annual volatility: {target_vol:.2%}")
    print(f"Expected Sharpe ratio (gross): {target_sharpe:.3f}")
    print(f"Expected Sharpe ratio (net entry cost): {target_net_sharpe:.3f}")
    print(f"Estimated one-time turnover from current holdings: {target_turnover:.2%}")
    print(f"Estimated one-time transaction cost: {target_entry_cost:.2%}")
    print(f"Recommended rebalance cadence: {recommendation['IntervalLabel']}")
    print(f"Estimated annual friction drag at recommended cadence: {float(recommendation['AnnualizedFrictionDrag']):.2%}")

    if high_corr_pairs:
        pair_preview = ", ".join([f"{a}-{b} ({c:.2f})" for a, b, c in high_corr_pairs[:5]])
        print(f"High-correlation pairs detected: {pair_preview}")
    else:
        print("No high-correlation pairs above threshold.")

    if not diversifier_suggestions.empty:
        suggestion_text = ", ".join([f"{ticker} (abs corr {value:.2f})" for ticker, value in diversifier_suggestions.items()])
        print(f"Potential diversifiers: {suggestion_text}")

    print("\nGenerated output files:")
    print(f"- {paths.weights_csv}")
    print(f"- {paths.corr_csv}")
    print(f"- {paths.rebalance_csv}")
    print(f"- {paths.corr_png}")
    print(f"- {paths.frontier_png}")
    print(f"- {paths.summary_csv}")

    if args.show_plots:
        plt.show()
    else:
        plt.close(fig_corr)
        plt.close(fig_frontier)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
