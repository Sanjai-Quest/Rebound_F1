"""Simple baseline predictors for REBOUND event targets."""

from __future__ import annotations

import pandas as pd


def b0_zero(train: pd.DataFrame, evaluate: pd.DataFrame) -> pd.Series:
    del train
    return pd.Series(0.0, index=evaluate.index, name="B0_zero")


def b1_median(train: pd.DataFrame, evaluate: pd.DataFrame) -> pd.Series:
    median = pd.to_numeric(train["target_pace_delta"], errors="coerce").dropna().median()
    if pd.isna(median):
        raise ValueError("B1 training targets contain no usable values")
    return pd.Series(float(median), index=evaluate.index, name="B1_median")


def b2_transition(train: pd.DataFrame, evaluate: pd.DataFrame) -> pd.Series:
    if "transition" not in train.columns or "transition" not in evaluate.columns:
        fallback = b1_median(train, evaluate)
        fallback.name = "B2_transition"
        return fallback

    global_median = pd.to_numeric(
        train["target_pace_delta"], errors="coerce"
    ).dropna().median()
    if pd.isna(global_median):
        raise ValueError("B2 training targets contain no usable values")

    predictions = []
    for transition in evaluate["transition"].tolist():
        group = train.loc[
            train["transition"].astype(str) == str(transition),
            "target_pace_delta",
        ]
        group = pd.to_numeric(group, errors="coerce").dropna()
        predictions.append(float(group.median()) if len(group) >= 10 else float(global_median))
    return pd.Series(predictions, index=evaluate.index, name="B2_transition")


def b3_circuit_prior(train: pd.DataFrame, evaluate: pd.DataFrame) -> pd.Series:
    fallback = float(
        pd.to_numeric(train["target_pace_delta"], errors="coerce").dropna().median()
    )
    if "circuit_prior_median_delta" not in evaluate.columns:
        return pd.Series(fallback, index=evaluate.index, name="B3_circuit_prior")
    values = pd.to_numeric(
        evaluate["circuit_prior_median_delta"], errors="coerce"
    )
    predictions = values.where(values.notna(), fallback)
    return predictions.astype(float).rename("B3_circuit_prior")


def b4_race_context(train: pd.DataFrame, evaluate: pd.DataFrame) -> pd.Series:
    fallback = float(
        pd.to_numeric(train["target_pace_delta"], errors="coerce").dropna().median()
    )
    if "race_ctx_median_delta" not in evaluate.columns or "race_ctx_n" not in evaluate.columns:
        return pd.Series(fallback, index=evaluate.index, name="B4_race_context")

    median = pd.to_numeric(evaluate["race_ctx_median_delta"], errors="coerce")
    count = pd.to_numeric(evaluate["race_ctx_n"], errors="coerce")
    usable = median.notna() & (count >= 3)
    predictions = median.where(usable, fallback)
    return predictions.astype(float).rename("B4_race_context")
