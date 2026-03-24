from __future__ import annotations

import os
import concurrent.futures as cf
import itertools

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - fallback when xgboost is unavailable
    xgb = None
    XGBClassifier = None

from ai_trading.backtest import optimize_thresholds


def train_test_split_time(df: pd.DataFrame, split_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * split_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def _build_model(
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    max_features: str | float = "sqrt",
    prefer_gpu: bool = True,
    force_gpu: bool = False,
    n_jobs: int = -1,
):
    if force_gpu and XGBClassifier is None:
        raise RuntimeError("force_gpu=True but xgboost is not installed.")

    if XGBClassifier is not None:
        xgb_major = int(xgb.__version__.split(".")[0]) if xgb is not None else 1
        if prefer_gpu:
            if xgb_major >= 2:
                return XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    min_child_weight=max(1, min_samples_leaf),
                    random_state=42,
                    n_jobs=n_jobs,
                    tree_method="hist",
                    device="cuda",
                    verbosity=0,
                )
            return XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="binary:logistic",
                eval_metric="logloss",
                min_child_weight=max(1, min_samples_leaf),
                random_state=42,
                n_jobs=n_jobs,
                tree_method="gpu_hist",
                predictor="gpu_predictor",
                verbosity=0,
            )

        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            min_child_weight=max(1, min_samples_leaf),
            random_state=42,
            n_jobs=n_jobs,
            tree_method="hist",
            verbosity=0,
        )
        return model

    # Fallback path: scikit-learn random forest (CPU)
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=42,
        n_jobs=n_jobs,
    )


def _fit_with_auto_device(
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    force_gpu: bool = False,
):
    # Try GPU first for XGBoost, then CPU fallback.
    try:
        model.fit(x_train, y_train)
        return model, "gpu"
    except Exception as exc:
        if XGBClassifier is not None and isinstance(model, XGBClassifier):
            if force_gpu:
                raise RuntimeError(
                    "GPU training failed while force_gpu=True. "
                    "Check CUDA/GPU availability and XGBoost GPU build."
                ) from exc
            params = model.get_params()
            params.pop("predictor", None)
            params["tree_method"] = "hist"
            if "device" in params:
                params["device"] = "cpu"
            cpu_model = XGBClassifier(**params)
            cpu_model.fit(x_train, y_train)
            return cpu_model, "cpu"
        raise


def fit_model(x_train: pd.DataFrame, y_train: pd.Series, force_gpu: bool = False):
    model = _build_model(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=8,
        max_features="sqrt",
        prefer_gpu=True,
        force_gpu=force_gpu,
    )
    model, _ = _fit_with_auto_device(model, x_train, y_train, force_gpu=force_gpu)
    return model


def evaluate_direction(model, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    preds = model.predict(x_test)
    return accuracy_score(y_test, preds)


def tune_model_time_series(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    force_gpu: bool = False,
) -> tuple[object, dict]:
    """
    Simple per-symbol hyperparameter tuning on validation accuracy.
    """
    grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [4, 8, 16],
        "max_features": ["sqrt", 0.7],
    }

    best_model: object | None = None
    best_params: dict = {}
    best_score = -1.0

    for n_estimators in grid["n_estimators"]:
        for max_depth in grid["max_depth"]:
            for min_samples_leaf in grid["min_samples_leaf"]:
                for max_features in grid["max_features"]:
                    model = _build_model(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        max_features=max_features,
                        prefer_gpu=True,
                        force_gpu=force_gpu,
                    )
                    model, device_used = _fit_with_auto_device(
                        model,
                        x_train,
                        y_train,
                        force_gpu=force_gpu,
                    )
                    score = evaluate_direction(model, x_val, y_val)
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_params = {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "max_features": max_features,
                            "val_accuracy": float(score),
                            "device_used": device_used,
                            "model_family": "xgboost" if XGBClassifier is not None else "random_forest",
                        }

    if best_model is None:
        raise ValueError("Model tuning failed to produce a valid model.")
    return best_model, best_params


def tune_model_for_trading(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    fast_mode: bool = False,
    force_gpu: bool = False,
    max_workers: int = 1,
) -> tuple[object, dict]:
    """
    Per-symbol model tuning with trading objective:
    evaluate each model by optimized validation strategy score.
    """
    if fast_mode:
        grid = {
            "n_estimators": [200],
            "max_depth": [4, 6],
            "min_samples_leaf": [8, 16],
            "max_features": ["sqrt"],
        }
    else:
        grid = {
            "n_estimators": [200, 400],
            "max_depth": [4, 6, 8],
            "min_samples_leaf": [4, 8, 16],
            "max_features": ["sqrt", 0.7],
        }

    x_val = val_df[feature_cols]
    y_val = val_df["target"]
    cpu_count = os.cpu_count() or 4
    # Avoid oversubscribing CPU when evaluating multiple combos concurrently.
    # Each model fit gets a reduced thread budget.
    n_jobs_per_model = max(1, cpu_count // max_workers) if max_workers > 0 else -1
    combos = list(
        itertools.product(
            grid["n_estimators"],
            grid["max_depth"],
            grid["min_samples_leaf"],
            grid["max_features"],
        )
    )

    def evaluate_combo(combo: tuple[int, int, int, str | float]) -> tuple[float, object, dict]:
        n_estimators, max_depth, min_samples_leaf, max_features = combo
        model = _build_model(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            prefer_gpu=True,
            force_gpu=force_gpu,
            n_jobs=n_jobs_per_model,
        )
        model, device_used = _fit_with_auto_device(
            model,
            x_train,
            y_train,
            force_gpu=force_gpu,
        )
        val_prob = model.predict_proba(x_val)[:, 1]
        if fast_mode:
            best_trade = optimize_thresholds(
                df_eval=val_df,
                probs_up=val_prob,
                long_grid=[0.55, 0.60],
                short_grid=[0.45, 0.40],
                position_grid=[0.5, 1.0],
                min_confidence_grid=[0.00, 0.03],
                use_regime_filter_grid=[False, True],
            )
        else:
            best_trade = optimize_thresholds(df_eval=val_df, probs_up=val_prob)
        score = float(best_trade["score"])
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "val_accuracy": float(evaluate_direction(model, x_val, y_val)),
            "val_trade_score": score,
            "trade_params": best_trade,
            "device_used": device_used,
            "model_family": "xgboost" if XGBClassifier is not None else "random_forest",
        }
        return score, model, params

    best_model: object | None = None
    best_params: dict = {}
    best_score = -1e9

    if max_workers <= 1:
        for combo in combos:
            score, model, params = evaluate_combo(combo)
            if score > best_score:
                best_score = score
                best_model = model
                best_params = params
    else:
        workers = min(max_workers, len(combos))
        with cf.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(evaluate_combo, combo) for combo in combos]
            for fut in cf.as_completed(futures):
                score, model, params = fut.result()
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_params = params

    if best_model is None:
        raise ValueError("Trading-objective model tuning failed.")
    return best_model, best_params

