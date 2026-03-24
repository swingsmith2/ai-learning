from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ai_trading.backtest import optimize_thresholds, run_backtest
from ai_trading.features import FEATURE_COLS
from ai_trading.model import tune_model_for_trading


@dataclass
class WalkForwardConfig:
    train_size: int = 400
    test_size: int = 120
    step_size: int = 60
    val_ratio: float = 0.2
    cost_bps_open: float = 3.0
    cost_bps_close: float = 3.0
    slippage_bps: float = 2.0
    slippage_vol_mult: float = 120.0
    force_gpu: bool = False
    max_workers: int = 1


def run_walk_forward(df: pd.DataFrame, config: WalkForwardConfig) -> dict[str, Any]:
    """
    Rolling walk-forward:
    - For each window, train model on train slice
    - Tune thresholds/position on validation tail of train slice
    - Evaluate tuned settings on next test slice
    """
    n = len(df)
    if n < (config.train_size + config.test_size):
        raise ValueError("Not enough rows for configured walk-forward windows.")

    fold_results: list[dict[str, Any]] = []
    test_frames: list[pd.DataFrame] = []
    start = 0
    fold_id = 0

    while True:
        train_start = start
        train_end = train_start + config.train_size
        test_end = train_end + config.test_size
        if test_end > n:
            break

        train_df = df.iloc[train_start:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()

        val_size = max(int(len(train_df) * config.val_ratio), 40)
        if val_size >= len(train_df):
            break

        fit_df = train_df.iloc[:-val_size].copy()
        val_df = train_df.iloc[-val_size:].copy()

        model, tuned = tune_model_for_trading(
            x_train=fit_df[FEATURE_COLS],
            y_train=fit_df["target"],
            val_df=val_df,
            feature_cols=FEATURE_COLS,
            force_gpu=config.force_gpu,
            max_workers=config.max_workers,
        )
        best = optimize_thresholds(
            df_eval=val_df,
            probs_up=model.predict_proba(val_df[FEATURE_COLS])[:, 1],
            cost_bps_open=config.cost_bps_open,
            cost_bps_close=config.cost_bps_close,
            slippage_bps=config.slippage_bps,
            slippage_vol_mult=config.slippage_vol_mult,
            min_confidence_grid=[tuned["trade_params"]["min_confidence"]],
            use_regime_filter_grid=[tuned["trade_params"]["use_regime_filter"]],
        )

        test_prob = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
        bt_test, m_test = run_backtest(
            df_test=test_df,
            probs_up=test_prob,
            threshold_long=best["threshold_long"],
            threshold_short=best["threshold_short"],
            position_size=best["position_size"],
            min_confidence=best["min_confidence"],
            use_regime_filter=best["use_regime_filter"],
            cost_bps_open=config.cost_bps_open,
            cost_bps_close=config.cost_bps_close,
            slippage_bps=config.slippage_bps,
            slippage_vol_mult=config.slippage_vol_mult,
        )
        bt_test["fold"] = fold_id
        test_frames.append(bt_test)
        fold_results.append(
            {
                "fold": fold_id,
                "train_start": train_df["date"].iloc[0],
                "train_end": train_df["date"].iloc[-1],
                "test_start": test_df["date"].iloc[0],
                "test_end": test_df["date"].iloc[-1],
                "threshold_long": best["threshold_long"],
                "threshold_short": best["threshold_short"],
                "position_size": best["position_size"],
                "min_confidence": best["min_confidence"],
                "use_regime_filter": best["use_regime_filter"],
                "sharpe": m_test["sharpe"],
                "total_return": m_test["total_return"],
                "alpha_total_return": m_test["alpha_total_return"],
            }
        )

        fold_id += 1
        start += config.step_size

    if not test_frames:
        raise ValueError("No walk-forward fold generated. Adjust train/test/step sizes.")

    wf_df = pd.concat(test_frames, axis=0, ignore_index=True)
    wf_metrics = {
        "fold_count": len(fold_results),
        "mean_sharpe": float(np.mean([f["sharpe"] for f in fold_results])),
        "std_sharpe": float(np.std([f["sharpe"] for f in fold_results])),
        "mean_total_return": float(np.mean([f["total_return"] for f in fold_results])),
        "mean_alpha_total_return": float(np.mean([f["alpha_total_return"] for f in fold_results])),
    }
    return {
        "folds": fold_results,
        "walk_forward_df": wf_df,
        "summary": wf_metrics,
    }

