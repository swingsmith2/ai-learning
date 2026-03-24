from __future__ import annotations

import argparse
from pathlib import Path
import os

from ai_trading.backtest import bootstrap_significance, run_backtest
from ai_trading.data import load_price_data
from ai_trading.features import FEATURE_COLS, build_features
from ai_trading.model import evaluate_direction, train_test_split_time, tune_model_for_trading
from ai_trading.walkforward import WalkForwardConfig, run_walk_forward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Trading MVP")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV with OHLCV columns.")
    parser.add_argument("--symbol", type=str, default="SPY", help="Symbol name for local file lookup, e.g. SPY")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing downloaded CSV files.")
    parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon (days)")
    parser.add_argument("--split", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--cost-open-bps", type=float, default=3.0, help="Open transaction cost in bps")
    parser.add_argument("--cost-close-bps", type=float, default=3.0, help="Close transaction cost in bps")
    parser.add_argument("--slippage-bps", type=float, default=2.0, help="Base slippage in bps")
    parser.add_argument("--slippage-vol-mult", type=float, default=120.0, help="Volatility multiplier for dynamic slippage")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap samples for significance test")
    parser.add_argument("--wf-train-size", type=int, default=400, help="Walk-forward train window size")
    parser.add_argument("--wf-test-size", type=int, default=120, help="Walk-forward test window size")
    parser.add_argument("--wf-step-size", type=int, default=60, help="Walk-forward step size")
    parser.add_argument("--force-gpu", action="store_true", help="Force GPU training. Fail if GPU unavailable.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=-1,
        help="Max parallel workers for parameter search. Default=-1 means auto-detect CPU cores.",
    )
    return parser.parse_args()


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    args = parse_args()
    max_workers = args.max_workers
    if max_workers <= 0:
        cpu = os.cpu_count() or 4
        max_workers = max(1, cpu - 1)

    csv_path = args.csv
    if csv_path is None:
        symbol_key = args.symbol.lower().replace("-", "_")
        candidate = Path(args.data_dir) / f"{symbol_key}_daily.csv"
        if not candidate.exists():
            raise FileNotFoundError(
                f"Local data file not found: {candidate}. "
                f"Please run fetch_real_data.py first, or pass --csv explicitly."
            )
        csv_path = str(candidate)

    raw = load_price_data(csv_path=csv_path)
    feat = build_features(raw, horizon=args.horizon)
    train, test = train_test_split_time(feat, split_ratio=args.split)

    x_train, y_train = train[FEATURE_COLS], train["target"]
    x_test, y_test = test[FEATURE_COLS], test["target"]

    # Split train into fit/validation to optimize thresholds and position sizing.
    val_size = max(int(len(train) * 0.2), 40)
    fit_train = train.iloc[:-val_size].copy()
    val_train = train.iloc[-val_size:].copy()
    x_fit, y_fit = fit_train[FEATURE_COLS], fit_train["target"]
    model, tuned = tune_model_for_trading(
        x_train=x_fit,
        y_train=y_fit,
        val_df=val_train,
        feature_cols=FEATURE_COLS,
        force_gpu=args.force_gpu,
        max_workers=max_workers,
    )
    acc = evaluate_direction(model, x_test, y_test)
    best = tuned["trade_params"]

    prob_up = model.predict_proba(x_test)[:, 1]
    bt_df, metrics = run_backtest(
        df_test=test,
        probs_up=prob_up,
        threshold_long=best["threshold_long"],
        threshold_short=best["threshold_short"],
        position_size=best["position_size"],
        min_confidence=best["min_confidence"],
        use_regime_filter=best["use_regime_filter"],
        cost_bps_open=args.cost_open_bps,
        cost_bps_close=args.cost_close_bps,
        slippage_bps=args.slippage_bps,
        slippage_vol_mult=args.slippage_vol_mult,
    )

    boot = bootstrap_significance(
        strategy_ret=bt_df["strategy_ret"],
        benchmark_ret=bt_df["benchmark_ret"],
        n_bootstrap=args.bootstrap,
    )

    wf_cfg = WalkForwardConfig(
        train_size=args.wf_train_size,
        test_size=args.wf_test_size,
        step_size=args.wf_step_size,
        cost_bps_open=args.cost_open_bps,
        cost_bps_close=args.cost_close_bps,
        slippage_bps=args.slippage_bps,
        slippage_vol_mult=args.slippage_vol_mult,
        force_gpu=args.force_gpu,
        max_workers=max_workers,
    )
    wf = run_walk_forward(feat, wf_cfg)

    print("=" * 68)
    print("AI Trading MVP Results")
    print("=" * 68)
    print(f"Samples: {len(feat)} | Train: {len(train)} | Test: {len(test)}")
    print(f"Direction Accuracy: {acc:.4f}")
    print(
        f"Best Params (val): long={best['threshold_long']:.2f}, "
        f"short={best['threshold_short']:.2f}, "
        f"position={best['position_size']:.2f}, "
        f"min_conf={best['min_confidence']:.2f}, "
        f"regime={best['use_regime_filter']}"
    )
    print(
        f"Best Model: n_estimators={tuned['n_estimators']}, "
        f"max_depth={tuned['max_depth']}, "
        f"min_leaf={tuned['min_samples_leaf']}, "
        f"max_features={tuned['max_features']}, "
        f"val_trade_score={tuned['val_trade_score']:.3f}, "
        f"family={tuned['model_family']}, "
        f"device={tuned['device_used']}"
    )
    print("-" * 68)
    print(f"Total Return        : {fmt_pct(metrics['total_return'])}")
    print(f"Annualized Return   : {fmt_pct(metrics['annualized_return'])}")
    print(f"Annualized Vol      : {fmt_pct(metrics['annualized_volatility'])}")
    print(f"Sharpe              : {metrics['sharpe']:.3f}")
    print(f"Max Drawdown        : {fmt_pct(metrics['max_drawdown'])}")
    print(f"Trade Count         : {metrics['trade_count']}")
    print("-" * 68)
    print(f"Buy&Hold Return     : {fmt_pct(metrics['benchmark_total_return'])}")
    print(f"Buy&Hold Sharpe     : {metrics['benchmark_sharpe']:.3f}")
    print(f"Alpha (Total Return): {fmt_pct(metrics['alpha_total_return'])}")
    print("-" * 68)
    print("Bootstrap Significance (strategy - benchmark, daily excess):")
    print(f"Observed Mean Excess: {boot['observed_mean_excess']:.6f}")
    print(f"One-sided p-value   : {boot['p_value_one_sided']:.4f}")
    print(f"95% CI              : [{boot['ci_95_low']:.6f}, {boot['ci_95_high']:.6f}]")
    print("-" * 68)
    print("Walk-forward Stability:")
    print(f"Folds               : {wf['summary']['fold_count']}")
    print(f"Mean Sharpe         : {wf['summary']['mean_sharpe']:.3f}")
    print(f"Sharpe Std          : {wf['summary']['std_sharpe']:.3f}")
    print(f"Mean Total Return   : {fmt_pct(wf['summary']['mean_total_return'])}")
    print(f"Mean Alpha Return   : {fmt_pct(wf['summary']['mean_alpha_total_return'])}")
    print("=" * 68)
    print("\nLast 5 rows of backtest:")
    print(
        bt_df[
            [
                "date",
                "close",
                "prob_up",
                "position",
                "future_ret",
                "strategy_ret",
                "benchmark_ret",
                "equity",
                "benchmark_equity",
            ]
        ].tail(5)
    )


if __name__ == "__main__":
    main()

