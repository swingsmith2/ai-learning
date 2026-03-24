from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from ai_trading.backtest import optimize_thresholds


def train_test_split_time(df: pd.DataFrame, split_ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * split_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def fit_model(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_direction(model: RandomForestClassifier, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    preds = model.predict(x_test)
    return accuracy_score(y_test, preds)


def tune_model_time_series(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[RandomForestClassifier, dict]:
    """
    Simple per-symbol hyperparameter tuning on validation accuracy.
    """
    grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [4, 8, 16],
        "max_features": ["sqrt", 0.7],
    }

    best_model: RandomForestClassifier | None = None
    best_params: dict = {}
    best_score = -1.0

    for n_estimators in grid["n_estimators"]:
        for max_depth in grid["max_depth"]:
            for min_samples_leaf in grid["min_samples_leaf"]:
                for max_features in grid["max_features"]:
                    model = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        max_features=max_features,
                        random_state=42,
                        n_jobs=-1,
                    )
                    model.fit(x_train, y_train)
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
                        }

    if best_model is None:
        raise ValueError("Model tuning failed to produce a valid model.")
    return best_model, best_params


def tune_model_for_trading(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    val_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[RandomForestClassifier, dict]:
    """
    Per-symbol model tuning with trading objective:
    evaluate each model by optimized validation strategy score.
    """
    grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [4, 8, 16],
        "max_features": ["sqrt", 0.7],
    }

    best_model: RandomForestClassifier | None = None
    best_params: dict = {}
    best_score = -1e9

    x_val = val_df[feature_cols]
    y_val = val_df["target"]

    for n_estimators in grid["n_estimators"]:
        for max_depth in grid["max_depth"]:
            for min_samples_leaf in grid["min_samples_leaf"]:
                for max_features in grid["max_features"]:
                    model = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        max_features=max_features,
                        random_state=42,
                        n_jobs=-1,
                    )
                    model.fit(x_train, y_train)
                    val_prob = model.predict_proba(x_val)[:, 1]
                    best_trade = optimize_thresholds(df_eval=val_df, probs_up=val_prob)
                    score = float(best_trade["score"])
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_params = {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "max_features": max_features,
                            "val_accuracy": float(evaluate_direction(model, x_val, y_val)),
                            "val_trade_score": score,
                            "trade_params": best_trade,
                        }

    if best_model is None:
        raise ValueError("Trading-objective model tuning failed.")
    return best_model, best_params

