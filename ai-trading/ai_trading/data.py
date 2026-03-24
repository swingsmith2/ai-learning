from __future__ import annotations

import numpy as np
import pandas as pd


def load_price_data(csv_path: str | None = None, n_days: int = 1200, seed: int = 42) -> pd.DataFrame:
    """
    Load price data from CSV or generate synthetic close prices.
    CSV must include at least: date, close
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        if "date" not in df.columns or "close" not in df.columns:
            raise ValueError("CSV must contain 'date' and 'close' columns.")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        if "open" not in df.columns:
            df["open"] = df["close"].shift(1).fillna(df["close"])
        if "high" not in df.columns:
            df["high"] = df[["open", "close"]].max(axis=1)
        if "low" not in df.columns:
            df["low"] = df[["open", "close"]].min(axis=1)
        if "volume" not in df.columns:
            df["volume"] = 1_000_000.0
        return df[["date", "open", "high", "low", "close", "volume"]].copy()

    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="B")

    drift = 0.0004
    vol = 0.012
    rets = rng.normal(drift, vol, size=n_days)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(rng.normal(0.0, vol * 0.5, size=n_days))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.lognormal(mean=13.5, sigma=0.35, size=n_days)

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )

