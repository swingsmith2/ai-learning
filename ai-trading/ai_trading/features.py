from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Build simple multi-factor features and binary target.
    target = 1 if future return > 0 else 0
    """
    out = df.copy()
    out["ret_1"] = out["close"].pct_change(1)
    out["ret_5"] = out["close"].pct_change(5)
    out["ret_10"] = out["close"].pct_change(10)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()
    out["vol_60"] = out["ret_1"].rolling(60).std()
    out["mom_20"] = out["close"] / out["close"].rolling(20).mean() - 1.0
    out["mom_60"] = out["close"] / out["close"].rolling(60).mean() - 1.0
    out["rsi_14"] = _rsi(out["close"], period=14) / 100.0

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    prev_close = out["close"].shift(1)
    tr1 = out["high"] - out["low"]
    tr2 = (out["high"] - prev_close).abs()
    tr3 = (out["low"] - prev_close).abs()
    out["atr_14"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(14).mean()
    out["atr_pct"] = out["atr_14"] / out["close"]

    out["volume_z20"] = (
        (out["volume"] - out["volume"].rolling(20).mean())
        / out["volume"].rolling(20).std()
    )
    out["vol_price_trend"] = out["ret_1"] * out["volume_z20"]
    out["trend_strength_50"] = out["close"] / out["close"].rolling(50).mean() - 1.0
    out["regime_bull"] = (out["trend_strength_50"] > 0).astype(float)
    out["regime_low_vol"] = (out["vol_20"] < out["vol_60"]).astype(float)

    out["future_ret"] = out["close"].shift(-horizon) / out["close"] - 1.0
    out["target"] = (out["future_ret"] > 0).astype(int)

    out = out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return out


FEATURE_COLS = [
    "ret_1",
    "ret_5",
    "ret_10",
    "vol_10",
    "vol_20",
    "vol_60",
    "mom_20",
    "mom_60",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_14",
    "atr_pct",
    "volume_z20",
    "vol_price_trend",
    "trend_strength_50",
    "regime_bull",
    "regime_low_vol",
]

