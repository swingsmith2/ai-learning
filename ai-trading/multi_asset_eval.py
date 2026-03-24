from __future__ import annotations

import argparse
import concurrent.futures as cf
from pathlib import Path

import pandas as pd

from ai_trading.backtest import bootstrap_significance, run_backtest
from ai_trading.features import FEATURE_COLS, build_features
from ai_trading.model import evaluate_direction, train_test_split_time, tune_model_for_trading
from ai_trading.walkforward import WalkForwardConfig, run_walk_forward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch evaluate multiple symbols.")
    parser.add_argument(
        "--symbols",
        type=str,
        default="SPY,QQQ,AAPL,MSFT,BTC-USD",
        help="Comma-separated symbols",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing downloaded CSV files.")
    parser.add_argument("--out", type=str, default="outputs/multi_asset_results.csv", help="Output result CSV")
    parser.add_argument("--bootstrap", type=int, default=500, help="Bootstrap samples per symbol")
    parser.add_argument("--fast-mode", action="store_true", help="Run a faster, reduced-search evaluation mode")
    parser.add_argument("--force-gpu", action="store_true", help="Force GPU training. Fail if GPU unavailable.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=-1,
        help="Max parallel workers for model/symbol evaluation. Default=-1 means auto-detect CPU cores.",
    )
    return parser.parse_args()


def load_symbol_data(symbol: str, data_dir: str) -> pd.DataFrame:
    symbol_key = symbol.lower().replace("-", "_")
    csv_path = Path(data_dir) / f"{symbol_key}_daily.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing local file: {csv_path}. "
            f"Please run fetch_real_data.py for {symbol} first."
        )

    df = pd.read_csv(csv_path)
    required = {"date", "open", "high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} missing required columns: {sorted(required)}")

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def evaluate_symbol(
    symbol: str,
    data_dir: str,
    bootstrap_n: int,
    fast_mode: bool = False,
    force_gpu: bool = False,
    max_workers: int = 1,
) -> dict:
    df = load_symbol_data(symbol, data_dir=data_dir)
    feat = build_features(df, horizon=1)
    train, test = train_test_split_time(feat, split_ratio=0.7)
    val_size = max(int(len(train) * 0.2), 40)
    fit_train = train.iloc[:-val_size].copy()
    val_train = train.iloc[-val_size:].copy()

    model, model_params = tune_model_for_trading(
        x_train=fit_train[FEATURE_COLS],
        y_train=fit_train["target"],
        val_df=val_train,
        feature_cols=FEATURE_COLS,
        fast_mode=fast_mode,
        force_gpu=force_gpu,
        max_workers=max_workers,
    )
    acc = evaluate_direction(model, test[FEATURE_COLS], test["target"])
    best = model_params["trade_params"]

    prob_up = model.predict_proba(test[FEATURE_COLS])[:, 1]
    bt, metrics = run_backtest(
        df_test=test,
        probs_up=prob_up,
        threshold_long=best["threshold_long"],
        threshold_short=best["threshold_short"],
        position_size=best["position_size"],
        min_confidence=best["min_confidence"],
        use_regime_filter=best["use_regime_filter"],
    )

    boot = bootstrap_significance(
        strategy_ret=bt["strategy_ret"],
        benchmark_ret=bt["benchmark_ret"],
        n_bootstrap=bootstrap_n,
    )

    wf_cfg = WalkForwardConfig(
        train_size=300 if fast_mode else 400,
        test_size=90 if fast_mode else 120,
        step_size=90 if fast_mode else 60,
        force_gpu=force_gpu,
        max_workers=max_workers,
    )
    wf = run_walk_forward(feat, wf_cfg)

    # Next-day style signal (based on latest available feature row).
    latest = feat.iloc[-1]
    next_prob_up = float(model.predict_proba(feat[FEATURE_COLS].iloc[[-1]])[0, 1])
    next_abs_conf = abs(next_prob_up - 0.5)
    next_regime_ok = bool((latest.get("regime_bull", 1.0) > 0.5) and (latest.get("regime_low_vol", 1.0) > 0.5))
    next_action = "FLAT"
    next_reason = "No threshold trigger"
    if next_prob_up >= best["threshold_long"]:
        next_action = "LONG"
        next_reason = "Probability above long threshold"
    elif next_prob_up <= best["threshold_short"]:
        next_action = "SHORT"
        next_reason = "Probability below short threshold"

    if next_action != "FLAT" and next_abs_conf < best["min_confidence"]:
        next_action = "FLAT"
        next_reason = "Confidence filter blocked"
    if next_action != "FLAT" and best["use_regime_filter"] and (not next_regime_ok):
        next_action = "FLAT"
        next_reason = "Regime filter blocked"

    return {
        "symbol": symbol,
        "rows": len(feat),
        "direction_acc": acc,
        "best_long": best["threshold_long"],
        "best_short": best["threshold_short"],
        "best_position": best["position_size"],
        "best_min_confidence": best["min_confidence"],
        "best_use_regime_filter": best["use_regime_filter"],
        "model_n_estimators": model_params["n_estimators"],
        "model_max_depth": model_params["max_depth"],
        "model_min_samples_leaf": model_params["min_samples_leaf"],
        "model_max_features": model_params["max_features"],
        "model_val_accuracy": model_params["val_accuracy"],
        "model_val_trade_score": model_params["val_trade_score"],
        "model_family": model_params["model_family"],
        "device_used": model_params["device_used"],
        "strategy_total_return": metrics["total_return"],
        "strategy_sharpe": metrics["sharpe"],
        "max_drawdown": metrics["max_drawdown"],
        "benchmark_total_return": metrics["benchmark_total_return"],
        "benchmark_sharpe": metrics["benchmark_sharpe"],
        "alpha_total_return": metrics["alpha_total_return"],
        "bootstrap_p_value": boot["p_value_one_sided"],
        "wf_folds": wf["summary"]["fold_count"],
        "wf_mean_sharpe": wf["summary"]["mean_sharpe"],
        "wf_mean_alpha_total_return": wf["summary"]["mean_alpha_total_return"],
        "next_prob_up": next_prob_up,
        "next_direction": "UP" if next_prob_up >= 0.5 else "DOWN",
        "next_confidence_abs": next_abs_conf,
        "next_trade_action": next_action,
        "next_trade_reason": next_reason,
    }


def main() -> None:
    args = parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    bootstrap_n = min(args.bootstrap, 100) if args.fast_mode else args.bootstrap
    results = []

    total_workers = args.max_workers
    if total_workers <= 0:
        import os

        cpu = os.cpu_count() or 4
        total_workers = max(1, cpu - 1)
    symbol_workers = min(total_workers, len(symbols))
    # Split the worker budget: symbol-level workers are threads,
    # and per-symbol parameter search also uses workers.
    internal_workers = max(1, total_workers // symbol_workers)
    if symbol_workers <= 1:
        for symbol in symbols:
            try:
                print(f"\n=== Evaluating {symbol} ===")
                row = evaluate_symbol(
                    symbol=symbol,
                    data_dir=args.data_dir,
                    bootstrap_n=bootstrap_n,
                    fast_mode=args.fast_mode,
                    force_gpu=args.force_gpu,
                    max_workers=internal_workers,
                )
                print(
                    f"alpha={row['alpha_total_return']:.2%}, "
                    f"sharpe={row['strategy_sharpe']:.3f}, "
                    f"p={row['bootstrap_p_value']:.4f}"
                )
                results.append(row)
            except Exception as exc:
                print(f"[WARN] {symbol} failed: {exc}")
    else:
        with cf.ThreadPoolExecutor(max_workers=symbol_workers) as executor:
            futures = {
                executor.submit(
                    evaluate_symbol,
                    symbol=symbol,
                    data_dir=args.data_dir,
                    bootstrap_n=bootstrap_n,
                    fast_mode=args.fast_mode,
                    force_gpu=args.force_gpu,
                    max_workers=internal_workers,
                ): symbol
                for symbol in symbols
            }
            for fut in cf.as_completed(futures):
                symbol = futures[fut]
                try:
                    row = fut.result()
                    print(
                        f"[{symbol}] alpha={row['alpha_total_return']:.2%}, "
                        f"sharpe={row['strategy_sharpe']:.3f}, "
                        f"p={row['bootstrap_p_value']:.4f}"
                    )
                    results.append(row)
                except Exception as exc:
                    print(f"[WARN] {symbol} failed: {exc}")

    if not results:
        raise RuntimeError("No symbol evaluated successfully.")

    out_df = pd.DataFrame(results)
    out_df = out_df.sort_values(["alpha_total_return", "strategy_sharpe"], ascending=False).reset_index(drop=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print("\n=== Ranked Results (top first) ===")
    show_cols = [
        "symbol",
        "strategy_total_return",
        "benchmark_total_return",
        "alpha_total_return",
        "strategy_sharpe",
        "benchmark_sharpe",
        "bootstrap_p_value",
        "wf_mean_sharpe",
        "wf_mean_alpha_total_return",
    ]
    print(out_df[show_cols].to_string(index=False))
    print(f"\nSaved report: {out_path}")


if __name__ == "__main__":
    main()

