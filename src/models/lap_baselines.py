"""Lap-level persistence and group-median baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd


class L0Persistence:
    def fit(self, X_seq, X_ctx, y, index):
        return self

    def predict(self, X_seq, X_ctx):
        return np.zeros(len(X_seq), dtype=float)


class L1GroupMedian:
    def fit(self, X_seq, X_ctx, y, index):
        index = index.copy()
        index["jump_position"] = pd.to_numeric(index["jump_position"], errors="coerce").fillna(0).astype(int)
        index["new_compound_ord"] = np.nan
        if X_ctx.shape[1] >= 3:
            index["new_compound_ord"] = X_ctx[:, 2]
        frame = pd.DataFrame({
            "jump_position": index["jump_position"].to_numpy(),
            "compound": index["new_compound_ord"].to_numpy(),
            "y": np.asarray(y, dtype=float),
        })
        self.position_medians = {}
        for position in (0, 1, 2, 3, 4, 5):
            if position == 0:
                values = frame.loc[frame["jump_position"] == 0, "y"]
            elif position <= 4:
                values = frame.loc[frame["jump_position"].isin([1, 2, 3, 4]), "y"]
            else:
                values = frame.loc[frame["jump_position"] == 5, "y"]
            self.position_medians[position] = float(values.median()) if len(values) else 0.0
        self.compound_medians = {}
        position5 = frame.loc[frame["jump_position"] == 5]
        for compound, values in position5.groupby("compound"):
            if len(values) >= 30:
                self.compound_medians[float(compound)] = float(values["y"].median())
        return self

    def predict(self, X_seq, X_ctx, jump_position=None):
        if jump_position is None:
            jump_position = np.zeros(len(X_seq), dtype=int)
        compounds = X_ctx[:, 2] if X_ctx.shape[1] >= 3 else np.zeros(len(X_seq))
        result = np.empty(len(X_seq), dtype=float)
        positions = np.asarray(jump_position)
        for index, (position, compound) in enumerate(zip(positions, compounds)):
            if position == 0:
                result[index] = self.position_medians[0]
            elif 1 <= position <= 4:
                result[index] = self.position_medians[position]
            else:
                result[index] = self.compound_medians.get(
                    float(compound),
                    self.position_medians[5],
                )
        return result
