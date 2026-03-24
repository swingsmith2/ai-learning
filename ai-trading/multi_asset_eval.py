from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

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
    parser.add_argument("--start", type=str, default="2018-01-01", help="Start date")
    parser.add_argument("--out", type=str, default="outputs/multi_asset_results.csv", help="Output result CSV")
    parser.add_argument("--bootstrap", type=int, default=500, help="Bootstrap samples per symbol")
    return parser.parse_args()


def load_symbol_data(symbol: str, start: str) -> pd.DataFrame:
    raw = yf.download(symbol, start=start, interval="1d", auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data for symbol={symbol}")
    if isinstance(raw.columns, pd.MultiIndex):
        open_ = raw["Open"][symbol]
        high = raw["High"][symbol]
        low = raw["Low"][symbol]
        close = raw["Close"][symbol]
        volume = raw["Volume"][symbol]
    else:
        open_ = raw["Open"]
        high = raw["High"]
        low = raw["Low"]
        close = raw["Close"]
        volume = raw["Volume"]

    df = pd.concat(
        [
            open_.to_frame(name="open"),
            high.to_frame(name="high"),
            low.to_frame(name="low"),
            close.to_frame(name="close"),
            volume.to_frame(name="volume"),
        ],
        axis=1,
    ).reset_index().rename(columns={"Date": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def evaluate_symbol(symbol: str, start: str, bootstrap_n: int) -> dict:
    df = load_symbol_data(symbol, start=start)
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

    wf = run_walk_forward(feat, WalkForwardConfig())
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
        "strategy_total_return": metrics["total_return"],
        "strategy_sharpe": metrics["sharpe"],
        "benchmark_total_return": metrics["benchmark_total_return"],
        "benchmark_sharpe": metrics["benchmark_sharpe"],
        "alpha_total_return": metrics["alpha_total_return"],
        "bootstrap_p_value": boot["p_value_one_sided"],
        "wf_folds": wf["summary"]["fold_count"],
        "wf_mean_sharpe": wf["summary"]["mean_sharpe"],
        "wf_mean_alpha_total_return": wf["summary"]["mean_alpha_total_return"],
    }


def main() -> None:
    args = parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    results = []

    for symbol in symbols:
        try:
            print(f"\n=== Evaluating {symbol} ===")
            row = evaluate_symbol(symbol, start=args.start, bootstrap_n=args.bootstrap)
            print(
                f"alpha={row['alpha_total_return']:.2%}, "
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

