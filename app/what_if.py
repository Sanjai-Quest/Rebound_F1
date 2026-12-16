"""Counterfactual inputs for the frozen Huber ridge model."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


COMPOUND_ORDER = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
ORDER_TO_COMPOUND = {value: key for key, value in COMPOUND_ORDER.items()}


def apply_what_if_changes(
    original: pd.DataFrame,
    old_tyre_age: int,
    new_compound: str,
    track_temp: float | None,
) -> pd.DataFrame:
    changed = original.copy()
    old_order = int(round(float(changed.iloc[0]["old_compound_ord"])))
    if old_order not in ORDER_TO_COMPOUND:
        raise ValueError(f"Unknown old tyre compound ordinal: {old_order}")
    new_compound = new_compound.upper()
    if new_compound not in COMPOUND_ORDER:
        raise ValueError(f"Unknown new tyre compound: {new_compound}")

    changed.loc[:, "old_tyre_age"] = int(old_tyre_age)
    new_order = COMPOUND_ORDER[new_compound]
    changed.loc[:, "new_compound_ord"] = new_order
    changed.loc[:, "compound_step"] = new_order - old_order
    changed["new_is_soft"] = float(new_compound == "SOFT")
    changed["new_is_medium"] = float(new_compound == "MEDIUM")
    changed["new_is_hard"] = float(new_compound == "HARD")
    changed["same_compound"] = float(
        new_compound == ORDER_TO_COMPOUND[old_order]
    )
    if track_temp is not None:
        changed.loc[:, "track_temp"] = float(track_temp)
    return changed


def predict_with_contributions(model, features: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    prediction = float(np.asarray(model.predict(features), dtype=float).reshape(-1)[0])
    transformed = model.preprocessor.transform(features)
    contributions = np.asarray(transformed[0], dtype=float) * np.asarray(
        model.coef_[1:], dtype=float
    )
    names = list(model.preprocessor.output_features_)
    if len(contributions) != len(names):
        raise ValueError("Frozen model feature contributions do not match its saved schema")
    table = pd.DataFrame(
        {
            "feature": names,
            "contribution_s_per_lap": contributions,
        }
    )
    table["absolute_contribution"] = table["contribution_s_per_lap"].abs()
    table = table.sort_values(
        ["absolute_contribution", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).head(5)
    return prediction, table.reset_index(drop=True)


def at_real_values(features: pd.DataFrame) -> Mapping[str, float | str | None]:
    row = features.iloc[0]
    compound = ORDER_TO_COMPOUND.get(int(round(float(row["new_compound_ord"]))))
    if compound is None:
        raise ValueError("The saved stop has an unsupported replacement compound")
    track_temp = pd.to_numeric(pd.Series([row["track_temp"]]), errors="coerce").iloc[0]
    return {
        "old_tyre_age": int(round(float(row["old_tyre_age"]))),
        "new_compound": compound,
        "track_temp": None if pd.isna(track_temp) else float(track_temp),
    }
