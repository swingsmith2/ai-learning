from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(
    df_test: pd.DataFrame,
    probs_up: np.ndarray,
    threshold_long: float = 0.55,
    threshold_short: float = 0.45,
    position_size: float = 1.0,
    cost_bps_open: float = 3.0,
    cost_bps_close: float = 3.0,
    slippage_bps: float = 2.0,
    slippage_vol_mult: float = 120.0,
    min_confidence: float = 0.0,
    use_regime_filter: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Backtest with long/short/flat positions:
    - long if p(up) >= threshold_long
    - short if p(up) <= threshold_short
    - flat otherwise
    """
    bt = df_test.copy().reset_index(drop=True)
    bt["prob_up"] = probs_up
    bt["position"] = 0
    bt.loc[bt["prob_up"] >= threshold_long, "position"] = 1
    bt.loc[bt["prob_up"] <= threshold_short, "position"] = -1
    if min_confidence > 0:
        bt.loc[(bt["prob_up"] - 0.5).abs() < min_confidence, "position"] = 0
    if use_regime_filter and "regime_bull" in bt.columns and "regime_low_vol" in bt.columns:
        # Only trade in bull + low-volatility regime.
        regime_ok = (bt["regime_bull"] > 0.5) & (bt["regime_low_vol"] > 0.5)
        bt.loc[~regime_ok, "position"] = 0
    bt["position"] = bt["position"] * position_size

    bt["position_prev"] = bt["position"].shift(1).fillna(0)
    bt["position_prev_prev"] = bt["position_prev"].shift(1).fillna(0)
    bt["turnover"] = (bt["position_prev"] - bt["position_prev_prev"]).abs()
    bt["is_open"] = ((bt["position_prev_prev"] == 0) & (bt["position_prev"] != 0)).astype(float)
    bt["is_close"] = ((bt["position_prev_prev"] != 0) & (bt["position_prev"] == 0)).astype(float)
    bt["is_flip"] = (
        (bt["position_prev_prev"] != 0)
        & (bt["position_prev"] != 0)
        & (np.sign(bt["position_prev_prev"]) != np.sign(bt["position_prev"]))
    ).astype(float)

    vol_proxy = bt["vol_20"] if "vol_20" in bt.columns else bt["future_ret"].rolling(20).std().fillna(0.0)
    bt["slippage_bps_dynamic"] = slippage_bps + slippage_vol_mult * vol_proxy.clip(lower=0.0)
    bt["trade_event_count"] = bt["is_open"] + bt["is_close"] + (2.0 * bt["is_flip"])
    bt["cost_open_close"] = ((cost_bps_open / 10000.0) * bt["is_open"]) + ((cost_bps_close / 10000.0) * bt["is_close"])
    bt["cost_flip"] = ((cost_bps_open + cost_bps_close) / 10000.0) * bt["is_flip"]
    bt["cost_slippage"] = (bt["slippage_bps_dynamic"] / 10000.0) * bt["trade_event_count"]
    bt["total_cost"] = bt["cost_open_close"] + bt["cost_flip"] + bt["cost_slippage"]

    bt["strategy_ret_gross"] = bt["position_prev"] * bt["future_ret"]
    bt["strategy_ret"] = bt["strategy_ret_gross"] - bt["total_cost"]
    bt["equity"] = (1.0 + bt["strategy_ret"]).cumprod()
    bt["benchmark_ret"] = bt["future_ret"]
    bt["benchmark_equity"] = (1.0 + bt["benchmark_ret"]).cumprod()

    metrics = _compute_metrics(
        strategy_ret=bt["strategy_ret"],
        equity=bt["equity"],
        turnover=bt["turnover"],
        benchmark_ret=bt["benchmark_ret"],
        benchmark_equity=bt["benchmark_equity"],
    )
    return bt, metrics


def _compute_metrics(
    strategy_ret: pd.Series,
    equity: pd.Series,
    turnover: pd.Series,
    benchmark_ret: pd.Series,
    benchmark_equity: pd.Series,
) -> dict:
    total_return = equity.iloc[-1] - 1.0 if len(equity) else 0.0
    ann_factor = 252
    mu = strategy_ret.mean()
    sigma = strategy_ret.std(ddof=0)
    ann_return = (1.0 + mu) ** ann_factor - 1.0 if len(strategy_ret) else 0.0
    ann_vol = sigma * np.sqrt(ann_factor)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_drawdown = drawdown.min() if len(drawdown) else 0.0

    trade_count = int((turnover > 0).sum())

    bench_total_return = benchmark_equity.iloc[-1] - 1.0 if len(benchmark_equity) else 0.0
    bench_mu = benchmark_ret.mean()
    bench_sigma = benchmark_ret.std(ddof=0)
    bench_ann_return = (1.0 + bench_mu) ** ann_factor - 1.0 if len(benchmark_ret) else 0.0
    bench_ann_vol = bench_sigma * np.sqrt(ann_factor)
    bench_sharpe = bench_ann_return / bench_ann_vol if bench_ann_vol > 0 else 0.0
    bench_drawdown = benchmark_equity / benchmark_equity.cummax() - 1.0 if len(benchmark_equity) else pd.Series(dtype=float)
    bench_max_drawdown = bench_drawdown.min() if len(bench_drawdown) else 0.0

    return {
        "total_return": float(total_return),
        "annualized_return": float(ann_return),
        "annualized_volatility": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "trade_count": trade_count,
        "benchmark_total_return": float(bench_total_return),
        "benchmark_annualized_return": float(bench_ann_return),
        "benchmark_annualized_volatility": float(bench_ann_vol),
        "benchmark_sharpe": float(bench_sharpe),
        "benchmark_max_drawdown": float(bench_max_drawdown),
        "alpha_total_return": float(total_return - bench_total_return),
    }


def optimize_thresholds(
    df_eval: pd.DataFrame,
    probs_up: np.ndarray,
    long_grid: list[float] | None = None,
    short_grid: list[float] | None = None,
    position_grid: list[float] | None = None,
    cost_bps_open: float = 3.0,
    cost_bps_close: float = 3.0,
    slippage_bps: float = 2.0,
    slippage_vol_mult: float = 120.0,
    min_confidence_grid: list[float] | None = None,
    use_regime_filter_grid: list[bool] | None = None,
) -> dict:
    """Grid search threshold_long / threshold_short / position_size on eval set."""
    long_grid = long_grid or [0.52, 0.55, 0.58, 0.60]
    short_grid = short_grid or [0.48, 0.45, 0.42, 0.40]
    position_grid = position_grid or [0.5, 1.0]
    min_confidence_grid = min_confidence_grid or [0.00, 0.03, 0.05]
    use_regime_filter_grid = use_regime_filter_grid or [False, True]

    best: dict | None = None
    for t_long in long_grid:
        for t_short in short_grid:
            if t_short >= t_long:
                continue
            for pos in position_grid:
                for min_conf in min_confidence_grid:
                    for use_regime in use_regime_filter_grid:
                        _, m = run_backtest(
                            df_test=df_eval,
                            probs_up=probs_up,
                            threshold_long=t_long,
                            threshold_short=t_short,
                            position_size=pos,
                            cost_bps_open=cost_bps_open,
                            cost_bps_close=cost_bps_close,
                            slippage_bps=slippage_bps,
                            slippage_vol_mult=slippage_vol_mult,
                            min_confidence=min_conf,
                            use_regime_filter=use_regime,
                        )
                        calmar = (
                            m["annualized_return"] / abs(m["max_drawdown"])
                            if m["max_drawdown"] < 0
                            else 0.0
                        )
                        # Trading-objective score: Sharpe + Calmar blend, penalize low trades.
                        score = m["sharpe"] + 0.25 * calmar - (0.15 if m["trade_count"] < 15 else 0.0)
                        candidate = {
                            "threshold_long": t_long,
                            "threshold_short": t_short,
                            "position_size": pos,
                            "min_confidence": min_conf,
                            "use_regime_filter": use_regime,
                            "score": float(score),
                            "metrics": m,
                        }
                        if (best is None) or (candidate["score"] > best["score"]):
                            best = candidate

    if best is None:
        raise ValueError("No valid threshold combinations found.")
    return best


def bootstrap_significance(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Bootstrap test on mean excess return (strategy - benchmark).
    Returns p-value and confidence interval.
    """
    s = strategy_ret.to_numpy(dtype=float)
    b = benchmark_ret.to_numpy(dtype=float)
    n = min(len(s), len(b))
    if n == 0:
        return {
            "observed_mean_excess": 0.0,
            "p_value_one_sided": 1.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
        }

    excess = s[:n] - b[:n]
    observed = float(np.mean(excess))
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(excess[idx]))

    p_value = float(np.mean(means <= 0.0))
    ci_low = float(np.percentile(means, 2.5))
    ci_high = float(np.percentile(means, 97.5))
    return {
        "observed_mean_excess": observed,
        "p_value_one_sided": p_value,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
    }

