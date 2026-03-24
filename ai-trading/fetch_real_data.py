from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download real market data (Yahoo Finance).")
    parser.add_argument("--symbol", type=str, default="SPY", help="Ticker symbol, e.g. SPY, AAPL, BTC-USD")
    parser.add_argument("--start", type=str, default="2018-01-01", help="Start date: YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date: YYYY-MM-DD")
    parser.add_argument(
        "--out",
        type=str,
        default="data/spy_daily.csv",
        help="Output CSV path. Must contain date, close columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw = yf.download(
        tickers=args.symbol,
        start=args.start,
        end=args.end,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise ValueError(f"No data returned for symbol={args.symbol}")

    if isinstance(raw.columns, pd.MultiIndex):
        open_ = raw["Open"][args.symbol]
        high = raw["High"][args.symbol]
        low = raw["Low"][args.symbol]
        close = raw["Close"][args.symbol]
        volume = raw["Volume"][args.symbol]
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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to: {out_path}")
    print(df.head(3))
    print(df.tail(3))


if __name__ == "__main__":
    main()

