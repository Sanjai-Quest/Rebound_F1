"""Focused tests for Phase 06 EDA input isolation and descriptive noise."""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.eda_2023 import noise_floor_for_stint, read_csv_guarded


@pytest.mark.parametrize(
    "path",
    [
        "data/processed/rebound_events_2025.csv",
        "data/processed/canonical_laps_2026.csv",
        "data/holdout/2026/example.csv",
    ],
)
def test_eda_refuses_2025_and_2026_input_paths(path: str) -> None:
    with pytest.raises(ValueError, match="must not read"):
        read_csv_guarded(path)


def test_quadratic_noise_floor_recovers_known_synthetic_noise() -> None:
    lap_numbers = np.arange(2.0, 16.0)
    centered_laps = lap_numbers - lap_numbers.mean()
    design = np.column_stack(
        [np.ones_like(centered_laps), centered_laps, centered_laps**2]
    )
    raw_noise = np.sin(np.arange(len(lap_numbers), dtype="float64") * 1.7)
    orthogonal_noise = raw_noise - design @ np.linalg.lstsq(design, raw_noise, rcond=None)[0]
    known_noise = orthogonal_noise * (0.25 / np.std(orthogonal_noise, ddof=1))
    lap_times = 91.0 + 0.04 * centered_laps + 0.002 * centered_laps**2 + known_noise

    result = noise_floor_for_stint(lap_numbers, lap_times)
    expected_robust_sigma = 1.4826 * np.median(
        np.abs(known_noise - np.median(known_noise))
    )

    assert result["std_s"] == pytest.approx(np.std(known_noise, ddof=1), abs=1e-10)
    assert result["robust_sigma_s"] == pytest.approx(expected_robust_sigma, abs=1e-10)
