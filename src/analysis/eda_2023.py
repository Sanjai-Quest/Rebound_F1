"""Descriptive Phase 06 EDA for 2023 with structural-only 2024 checks."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "eda_report.md"
NOTEBOOK_PATH = ROOT / "notebooks" / "03_eda_2023.ipynb"
EVENTS_2023_PATH = Path("data/processed/rebound_events_2023.csv")
LAPS_2023_PATH = Path("data/processed/canonical_laps_2023.csv")
LAPS_2024_PATH = Path("data/processed/canonical_laps_2024.csv")
ALLOWED_INPUTS = {
    EVENTS_2023_PATH.as_posix(),
    LAPS_2023_PATH.as_posix(),
    LAPS_2024_PATH.as_posix(),
}
EVENT_FUNNELS = {
    2023: {"candidates": 962, "verified": 833, "eligible": 433, "evaluable": 391},
    2024: {"candidates": 865, "verified": 775, "eligible": 495, "evaluable": 467},
}
EVENT_FIVE_LAPS = (
    ("previous_lap_1", "previous_lap_1"),
    ("previous_lap_2", "previous_lap_2"),
    ("previous_lap_3", "previous_lap_3"),
    ("future_lap_1", "future_lap_1"),
    ("future_lap_2", "future_lap_2"),
)
STINT_KEYS = ["race_id", "driver_id", "stint_number"]
HISTORY_LENGTHS = (5, 8, 10)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
    }
)


def validate_input_path(path: str | Path) -> Path:
    """Reject all inputs except the explicitly permitted 2023 and structural 2024 files."""
    candidate = Path(path)
    if any(
        re.search(r"(?<!\d)20(?:25|26)(?!\d)", part) or part.lower() == "holdout"
        for part in candidate.parts
    ):
        raise ValueError(f"Phase 06 must not read 2025, 2026, or holdout inputs: {path}")

    resolved = candidate if candidate.is_absolute() else ROOT / candidate
    resolved = resolved.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve()).as_posix().lower()
    except ValueError as exc:
        raise ValueError(f"EDA input must be inside the repository: {path}") from exc
    if relative not in {item.lower() for item in ALLOWED_INPUTS}:
        raise ValueError(f"Input is not allow-listed for Phase 06: {path}")
    return resolved


def read_csv_guarded(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Read an allow-listed input only after applying the season guard."""
    return pd.read_csv(validate_input_path(path), low_memory=False, **kwargs)


def fit_quadratic_residuals(
    lap_numbers: Iterable[float],
    lap_times: Iterable[float],
) -> np.ndarray:
    """Fit a descriptive quadratic in lap number and return its residuals."""
    x = np.asarray(list(lap_numbers), dtype="float64")
    y = np.asarray(list(lap_times), dtype="float64")
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 3 or len(np.unique(x)) < 3:
        raise ValueError("A quadratic residual fit requires at least three distinct valid laps.")
    coefficients = np.polyfit(x, y, deg=2)
    return y - np.polyval(coefficients, x)


def noise_floor_for_stint(
    lap_numbers: Iterable[float],
    lap_times: Iterable[float],
) -> dict[str, Any]:
    """Return descriptive residual spread after removing a quadratic stint trend."""
    residuals = fit_quadratic_residuals(lap_numbers, lap_times)
    residual_median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - residual_median)))
    return {
        "residuals": residuals,
        "std_s": float(np.std(residuals, ddof=1)),
        "robust_sigma_s": 1.4826 * mad,
    }


def _save_figure(fig: Any, filename: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "REBOUND Phase 06 EDA"})
    plt.close(fig)
    return f"![{path.stem.replace('_', ' ')}](figures/{filename})"


def _format_float(value: Any, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _markdown_table(frame: pd.DataFrame, float_digits: int = 3) -> str:
    if frame.empty:
        return "_No observations._"
    values = frame.copy()
    for column in values.columns:
        if pd.api.types.is_float_dtype(values[column]):
            values[column] = values[column].map(
                lambda item: _format_float(item, float_digits)
            )
    headers = [str(column) for column in values.columns]
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    rows.extend(
        "| " + " | ".join(str(value).replace("|", "/") for value in row) + " |"
        for row in values.itertuples(index=False, name=None)
    )
    return "\n".join(rows)


def _iter_stints(laps: pd.DataFrame):
    valid = laps.loc[laps["stint_number"].notna()]
    for key, group in valid.groupby(STINT_KEYS, dropna=False, sort=True):
        yield key, group.sort_values("lap_number", kind="mergesort")


def _event_lap_lookup(laps: pd.DataFrame) -> dict[tuple[str, str, int], dict[str, Any]]:
    result: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in laps.to_dict(orient="records"):
        lap_number = pd.to_numeric(row.get("lap_number"), errors="coerce")
        if pd.isna(lap_number):
            continue
        key = (str(row["race_id"]), str(row["driver_id"]), int(lap_number))
        result[key] = row
    return result


def _event_quality_assessment(
    event: pd.Series,
    laps_by_key: dict[tuple[str, str, int], dict[str, Any]],
) -> tuple[str, str]:
    in_lap = int(event["pit_in_lap"])
    out_lap = int(event["pit_out_lap"])
    lap_numbers = (in_lap - 3, in_lap - 2, in_lap - 1, out_lap + 1, out_lap + 2)
    keys = [(str(event["race_id"]), str(event["driver_id"]), lap) for lap in lap_numbers]
    selected = [laps_by_key.get(key) for key in keys]
    if any(row is None for row in selected):
        return "Potential data problem", "At least one of the five scored laps is absent from the canonical table."
    issues = []
    for lap_number, row in zip(lap_numbers, selected):
        if not bool(row.get("is_clean_racing_lap")):
            issues.append(f"lap {lap_number}: {row.get('clean_fail_reason') or 'not clean'}")
    if issues:
        return "Potential data problem", "; ".join(issues)
    five_times = [float(event[name]) for name, _ in EVENT_FIVE_LAPS]
    pre_mean = float(np.mean(five_times[:3]))
    post_mean = float(np.mean(five_times[3:]))
    return (
        "Plausible racing variation",
        "All five baseline/target laps pass canonical clean-lap checks; "
        f"the displayed pre/post averages are {pre_mean:.3f}/{post_mean:.3f} s.",
    )


def _plot_funnel() -> tuple[str, pd.DataFrame]:
    funnel = EVENT_FUNNELS[2023]
    names = ["Candidates", "Verified swaps", "Eligible", "Evaluable"]
    counts = [funnel["candidates"], funnel["verified"], funnel["eligible"], funnel["evaluable"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y_positions = np.arange(len(names))
    bars = ax.barh(y_positions, counts, color=["#9aa0a6", "#4c78a8", "#72b7b2", "#f2cf5b"])
    ax.set_yticks(y_positions, names)
    ax.invert_yaxis()
    ax.set_xlabel("2023 events (count)")
    ax.set_title("2023 event funnel")
    ax.set_xlim(0, max(counts) * 1.12)
    for bar, count in zip(bars, counts):
        ax.text(count + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center")
    return _save_figure(fig, "eda_funnel.png"), pd.DataFrame(
        {"Stage": names, "Events": counts}
    )


def _plot_target_distribution(events: pd.DataFrame) -> tuple[str, dict[str, float]]:
    target = pd.to_numeric(events["target_pace_delta"], errors="coerce").dropna()
    quantiles = target.quantile([0.01, 0.05, 0.95, 0.99])
    stats = {
        "n": int(target.size),
        "mean": float(target.mean()),
        "median": float(target.median()),
        "std": float(target.std(ddof=1)),
        "p01": float(quantiles.loc[0.01]),
        "p05": float(quantiles.loc[0.05]),
        "p95": float(quantiles.loc[0.95]),
        "p99": float(quantiles.loc[0.99]),
        "share_below_zero": float(target.lt(0).mean()),
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(target, bins=30, color="#4c78a8", edgecolor="white")
    ax.axvline(0, color="#e45756", linestyle="--", linewidth=1)
    ax.set_xlabel("Target pace delta (s)")
    ax.set_ylabel("Evaluable events (count)")
    ax.set_title(f"2023 evaluable target distribution (n={stats['n']})")
    return _save_figure(fig, "eda_target_histogram.png"), stats


def _plot_compound_transitions(events: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    grouped = events.assign(
        transition=events["old_compound"].astype(str) + "->" + events["new_compound"].astype(str)
    )
    summary = (
        grouped.groupby("transition")["target_pace_delta"]
        .agg(n="count", median="median")
        .sort_values(["median", "n"], ascending=[True, False])
    )
    labels = [f"{name}\nn={int(summary.loc[name, 'n'])}" for name in summary.index]
    values = [
        grouped.loc[grouped["transition"].eq(name), "target_pace_delta"].to_numpy()
        for name in summary.index
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    box = ax.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#72b7b2")
    ax.axhline(0, color="#e45756", linestyle="--", linewidth=1)
    ax.set_xlabel("Old compound -> new compound (n shown)")
    ax.set_ylabel("Target pace delta (s)")
    ax.set_title("2023 target by tyre-compound transition")
    ax.tick_params(axis="x", labelrotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    for position, name in enumerate(summary.index, start=1):
        if int(summary.loc[name, "n"]) < 15:
            ax.text(position, 0.98, "n<15:\ndo not interpret", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color="#b22222")
    return _save_figure(fig, "eda_compound_transition.png"), summary.reset_index()


def _plot_race_targets(events: pd.DataFrame) -> tuple[str, pd.DataFrame, float]:
    groups = {
        str(race): group["target_pace_delta"].dropna().to_numpy()
        for race, group in events.groupby("race_name", sort=True)
    }
    order = sorted(groups, key=lambda race: (float(np.median(groups[race])), race))
    labels = [f"{race}\nn={len(groups[race])}" for race in order]
    values = [groups[race] for race in order]
    fig, ax = plt.subplots(figsize=(13, 6))
    box = ax.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#f2cf5b")
    ax.axhline(0, color="#e45756", linestyle="--", linewidth=1)
    ax.set_xlabel("Race, sorted by target median (n shown)")
    ax.set_ylabel("Target pace delta (s)")
    ax.set_title("2023 evaluable target by race")
    ax.tick_params(axis="x", labelrotation=55)

    target = events["target_pace_delta"].to_numpy(dtype="float64")
    overall_mean = float(np.mean(target))
    between = sum(
        len(group) * (float(group["target_pace_delta"].mean()) - overall_mean) ** 2
        for _, group in events.groupby("race_name", sort=True)
    ) / len(events)
    total = float(np.var(target, ddof=0))
    variance_share = between / total if total else float("nan")
    stats = (
        events.groupby("race_name")["target_pace_delta"]
        .agg(n="count", median="median", q25=lambda values: values.quantile(0.25),
             q75=lambda values: values.quantile(0.75))
        .assign(iqr=lambda table: table["q75"] - table["q25"])
        .sort_values(["median", "n"], ascending=[True, False])
        .reset_index()
    )
    return _save_figure(fig, "eda_race_target.png"), stats, variance_share


def _plot_candidate_inputs(
    events: pd.DataFrame,
    laps: pd.DataFrame,
) -> tuple[list[tuple[str, str, str, int, float | None]], list[str]]:
    outlap_weather = laps[["race_id", "driver_id", "lap_number", "track_temp_asof"]].copy()
    event_frame = events.merge(
        outlap_weather,
        left_on=["race_id", "driver_id", "pit_out_lap"],
        right_on=["race_id", "driver_id", "lap_number"],
        how="left",
        validate="many_to_one",
    )
    specs = [
        ("old_tyre_age", "Old tyre age at pit-in (laps)", None),
        ("replacement_tyre_age", "Replacement tyre age at out-lap (laps)", None),
        ("stint_loss_s", "Old-stint loss (s)", None),
        ("gap_ahead_at_outlap_s", "Gap ahead at out-lap (s)", None),
        ("race_ctx_median_delta", "Prior race-context median target (s)", event_frame["race_ctx_n"].gt(0)),
        ("track_temp_asof", "Out-lap track temperature (deg C)", None),
        ("pit_in_lap", "Pit-in lap number (lap)", None),
    ]
    results = []
    figures = []
    for column, label, mask in specs:
        subset = event_frame if mask is None else event_frame.loc[mask]
        x = pd.to_numeric(subset[column], errors="coerce")
        y = pd.to_numeric(subset["target_pace_delta"], errors="coerce")
        valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
        x = x.loc[valid]
        y = y.loc[valid]
        rho = (
            float(x.rank(method="average").corr(y.rank(method="average")))
            if len(x) >= 2
            else None
        )
        results.append((column, label, "Spearman rho", int(len(x)), rho))

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(x, y, alpha=0.6, s=22, color="#4c78a8", edgecolors="none")
        ax.axhline(0, color="#e45756", linestyle="--", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("Target pace delta (s)")
        rho_label = "NA" if rho is None or not np.isfinite(rho) else f"{rho:.3f}"
        ax.set_title(f"{label} vs target (n={len(x)}, Spearman rho={rho_label})")
        slug = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
        figures.append(_save_figure(fig, f"eda_scatter_{slug}.png"))
    return results, figures


def _plot_yellow_group(events: pd.DataFrame) -> pd.DataFrame:
    summary = (
        events.groupby("pit_window_yellow", dropna=False)["target_pace_delta"]
        .agg(n="count", median="median")
        .reset_index()
        .sort_values("pit_window_yellow", kind="mergesort")
    )
    return summary


def _plot_qatar_age(events: pd.DataFrame) -> tuple[str, pd.DataFrame, dict[str, float]]:
    qatar = events.loc[events["race_id"].eq("2023_qatar_grand_prix")].copy()
    ages = pd.to_numeric(qatar["old_tyre_age"], errors="coerce").dropna().astype(int)
    age_counts = ages.value_counts().sort_index().rename_axis("old_tyre_age").rename("events").reset_index()
    target = pd.to_numeric(qatar["target_pace_delta"], errors="coerce").dropna()
    other = events.loc[~events["race_id"].eq("2023_qatar_grand_prix"), "target_pace_delta"]
    qstats = {
        "n": int(target.size),
        "median": float(target.median()),
        "q25": float(target.quantile(0.25)),
        "q75": float(target.quantile(0.75)),
        "iqr": float(target.quantile(0.75) - target.quantile(0.25)),
        "other_n": int(other.notna().sum()),
        "other_median": float(other.median()),
        "other_q25": float(other.quantile(0.25)),
        "other_q75": float(other.quantile(0.75)),
        "other_iqr": float(other.quantile(0.75) - other.quantile(0.25)),
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(ages.min() - 0.5, ages.max() + 1.5, 1) if not ages.empty else 10
    ax.hist(ages, bins=bins, color="#f58518", edgecolor="white")
    ax.set_xlabel("Old tyre age at pit-in (laps)")
    ax.set_ylabel("Evaluable Qatar events (count)")
    ax.set_title(f"Qatar 2023 old-tyre-age distribution (n={len(ages)})")
    return _save_figure(fig, "eda_qatar_tyre_age.png"), age_counts, qstats


def _plot_entity_counts(events: pd.DataFrame, column: str, filename: str, title: str):
    counts = events[column].fillna("Unknown").value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, len(counts) * 0.28)))
    ax.barh(counts.index.astype(str), counts.values, color="#4c78a8")
    ax.set_xlabel("Evaluable 2023 events (count)")
    ax.set_ylabel(column.replace("_", " ").title())
    ax.set_title(f"{title} (n={len(events)})")
    for position, value in enumerate(counts.values):
        ax.text(value + max(counts.values) * 0.01, position, str(int(value)), va="center", fontsize=8)
    return _save_figure(fig, filename), counts.sort_values(ascending=False)


def _collect_quadratic_stints(laps: pd.DataFrame):
    residuals: list[float] = []
    records: list[dict[str, Any]] = []
    residuals_by_stint: dict[tuple[str, str, int], np.ndarray] = {}
    for key, group in _iter_stints(laps):
        clean = group.loc[group["is_clean_racing_lap"].astype(bool)].copy()
        if len(clean) < 8:
            continue
        result = noise_floor_for_stint(clean["lap_number"], clean["lap_time_seconds"])
        residuals.extend(result["residuals"].tolist())
        normalized_key = (str(key[0]), str(key[1]), int(key[2]))
        residuals_by_stint[normalized_key] = result["residuals"]
        for row, residual in zip(clean.to_dict(orient="records"), result["residuals"]):
            records.append({**row, "quadratic_residual_s": float(residual)})
    return np.asarray(residuals, dtype="float64"), pd.DataFrame(records), residuals_by_stint


def _plot_noise_floor(residuals: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(residuals, bins=40, color="#72b7b2", edgecolor="white")
    ax.axvline(0, color="#e45756", linestyle="--", linewidth=1)
    ax.set_xlabel("Quadratic-fit residual (s)")
    ax.set_ylabel("Clean laps in stints with >=8 clean laps (count)")
    ax.set_title(f"2023 within-stint residuals (n={len(residuals)})")
    return _save_figure(fig, "eda_noise_residual_histogram.png")


def _plot_warmup(laps: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    selected_indices = {2, 3, 4, 5, 6, 8, 10}
    records = []
    for _, group in _iter_stints(laps):
        ordered = group.sort_values("lap_number", kind="mergesort")
        first = ordered.iloc[0]
        if not bool(first["is_pit_out_lap"]):
            continue
        clean = ordered.loc[ordered["is_clean_racing_lap"].astype(bool)].copy()
        if clean.empty:
            continue
        best = float(clean["lap_time_seconds"].min())
        for row in clean.loc[clean["stint_lap_index"].isin(selected_indices)].to_dict(orient="records"):
            records.append(
                {
                    "compound": str(row["tyre_compound"]),
                    "stint_lap_index": int(row["stint_lap_index"]),
                    "delta_from_stint_best_s": float(row["lap_time_seconds"]) - best,
                }
            )
    frame = pd.DataFrame(records)
    summary = (
        frame.groupby(["compound", "stint_lap_index"])["delta_from_stint_best_s"]
        .agg(n="count", median="median")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    annotation_offsets = {"HARD": (-15, 9), "MEDIUM": (0, -15), "SOFT": (15, 9)}
    for compound, group in summary.groupby("compound", sort=True):
        group = group.sort_values("stint_lap_index")
        ax.plot(group["stint_lap_index"], group["median"], marker="o", label=compound)
        for row in group.itertuples(index=False):
            ax.annotate(f"n={int(row.n)}", (row.stint_lap_index, row.median),
                        textcoords="offset points", xytext=annotation_offsets.get(compound, (0, 8)),
                        ha="center", fontsize=7)
    ax.set_xticks(sorted(selected_indices))
    ax.set_xlabel("Stint lap index (laps)")
    ax.set_ylabel("Median lap time minus stint best (s)")
    ax.set_title("2023 post-pit stint warm-up by compound")
    ax.legend(title="Compound")
    return _save_figure(fig, "eda_warmup_curve.png"), summary


def _collect_stint_slopes(laps: pd.DataFrame) -> pd.DataFrame:
    records = []
    for key, group in _iter_stints(laps):
        clean = group.loc[group["is_clean_racing_lap"].astype(bool)].copy()
        if len(clean) < 10:
            continue
        x = pd.to_numeric(clean["stint_lap_index"], errors="coerce").to_numpy(dtype="float64")
        y = pd.to_numeric(clean["lap_time_seconds"], errors="coerce").to_numpy(dtype="float64")
        slope = float(np.polyfit(x, y, deg=1)[0])
        records.append(
            {
                "race_id": str(key[0]),
                "driver_id": str(key[1]),
                "stint_number": int(key[2]),
                "compound": str(clean["tyre_compound"].mode().iloc[0]),
                "circuit_id": str(clean["circuit_id"].mode().iloc[0]),
                "n_clean_laps": len(clean),
                "slope_s_per_lap": slope,
            }
        )
    return pd.DataFrame(records)


def _plot_slopes(slopes: pd.DataFrame, column: str, filename: str, xlabel: str, title: str):
    summary = (
        slopes.groupby(column)["slope_s_per_lap"]
        .agg(n="count", median="median", q25=lambda values: values.quantile(0.25),
             q75=lambda values: values.quantile(0.75))
        .assign(iqr=lambda table: table["q75"] - table["q25"])
        .sort_values("median")
        .reset_index()
    )
    values = [
        slopes.loc[slopes[column].eq(group), "slope_s_per_lap"].to_numpy()
        for group in summary[column]
    ]
    labels = [f"{group}\nn={int(n)}" for group, n in zip(summary[column], summary["n"])]
    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.75), 5))
    box = ax.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#b279a2")
    ax.axhline(0, color="#e45756", linestyle="--", linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Descriptive slope (s per lap)")
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    return _save_figure(fig, filename), summary


def _clean_run_lengths(laps: pd.DataFrame) -> list[int]:
    run_lengths: list[int] = []
    for _, group in _iter_stints(laps):
        ordered = group.sort_values("lap_number", kind="mergesort")
        current = 0
        previous_lap = None
        for row in ordered.itertuples(index=False):
            lap_number = int(row.lap_number)
            is_clean = bool(row.is_clean_racing_lap)
            if not is_clean or (previous_lap is not None and lap_number != previous_lap + 1):
                if current:
                    run_lengths.append(current)
                current = 0
            if is_clean:
                current += 1
            previous_lap = lap_number
        if current:
            run_lengths.append(current)
    return run_lengths


def _plot_run_lengths(run_lengths: list[int]) -> tuple[str, dict[int, int]]:
    counts = {
        history: int(sum(max(0, run_length - history) for run_length in run_lengths))
        for history in HISTORY_LENGTHS
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    if run_lengths:
        ax.hist(run_lengths, bins=np.arange(0.5, max(run_lengths) + 1.5, 1),
                color="#54a24b", edgecolor="white")
    for history in HISTORY_LENGTHS:
        ax.axvline(history, linestyle="--", linewidth=1, label=f"{history}-lap history")
    ax.set_xlabel("Consecutive clean-run length within a stint (laps)")
    ax.set_ylabel("Clean runs (count)")
    ax.set_title(f"2023 clean-run lengths (n={len(run_lengths)} runs)")
    ax.legend()
    return _save_figure(fig, "eda_clean_run_lengths.png"), counts


def _plot_traffic(
    laps: pd.DataFrame,
    quadratic_laps: pd.DataFrame,
) -> tuple[str, str, pd.DataFrame]:
    clean = laps.loc[laps["is_clean_racing_lap"].astype(bool)].copy()
    known_gap = pd.to_numeric(clean["gap_ahead_on_track_s"], errors="coerce").dropna()
    fig_gap, ax_gap = plt.subplots(figsize=(8, 4))
    ax_gap.hist(known_gap, bins=40, color="#eeca3b", edgecolor="white")
    ax_gap.set_xlabel("Gap to nearest earlier line crossing (s)")
    ax_gap.set_ylabel("Clean racing laps (count)")
    ax_gap.set_title(f"2023 clean-lap on-track gap (n={len(known_gap)})")
    gap_figure = _save_figure(fig_gap, "eda_gap_distribution.png")

    residuals = quadratic_laps.copy()
    residuals["gap_ahead_on_track_s"] = pd.to_numeric(
        residuals["gap_ahead_on_track_s"], errors="coerce"
    )
    residuals = residuals.loc[residuals["gap_ahead_on_track_s"].notna()]
    gap = residuals["gap_ahead_on_track_s"]
    residuals["traffic_band"] = np.select(
        [gap.lt(1.0), gap.between(1.0, 2.0, inclusive="both"), gap.gt(2.0)],
        ["<1.0 s", "1.0-2.0 s", ">2.0 s"],
        default="",
    )
    residuals = residuals.loc[residuals["traffic_band"].ne("")]
    order = ["<1.0 s", "1.0-2.0 s", ">2.0 s"]
    summary = (
        residuals.groupby("traffic_band")["quadratic_residual_s"]
        .agg(n="count", median="median")
        .reindex(order)
        .dropna()
        .reset_index()
    )
    values = [
        residuals.loc[residuals["traffic_band"].eq(band), "quadratic_residual_s"].to_numpy()
        for band in summary["traffic_band"]
    ]
    labels = [f"{band}\nn={int(n)}" for band, n in zip(summary["traffic_band"], summary["n"])]
    fig_resid, ax_resid = plt.subplots(figsize=(7, 4))
    box = ax_resid.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#ff9da6")
    ax_resid.axhline(0, color="#4c78a8", linestyle="--", linewidth=1)
    ax_resid.set_xlabel("Gap to car ahead at line (n shown)")
    ax_resid.set_ylabel("Observed lap time minus quadratic stint curve (s)")
    ax_resid.set_title("2023 descriptive pace residual by traffic band")
    return gap_figure, _save_figure(fig_resid, "eda_traffic_residuals.png"), summary


def _structural_summary(
    laps23: pd.DataFrame,
    laps24: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    fail_rows = []
    missing_rows = []
    for season, frame in ((2023, laps23), (2024, laps24)):
        clean = frame["is_clean_racing_lap"].astype(bool)
        rows.append(
            {
                "Season": season,
                "Canonical rows": len(frame),
                "Clean laps": int(clean.sum()),
                "Clean-lap share": float(clean.mean()),
            }
        )
        reasons = frame["clean_fail_reason"].fillna("").replace("", "clean").value_counts()
        for reason, count in reasons.items():
            fail_rows.append({"Season": season, "First-failure reason": reason, "Rows": int(count)})
        rates = frame.isna().mean().mul(100)
        if "clean_fail_reason" in rates:
            rates.loc["clean_fail_reason"] = 0.0
        for column, rate in rates.items():
            missing_rows.append({"Column": column, str(season): float(rate)})

    missing = pd.DataFrame(missing_rows).groupby("Column", as_index=False).first()
    return pd.DataFrame(rows), pd.DataFrame(fail_rows), missing


def _write_notebook(figure_files: list[str]) -> None:
    import nbformat
    from nbclient import NotebookClient

    cells = [
        nbformat.v4.new_markdown_cell(
            "# REBOUND Phase 06: 2023 exploratory data analysis\n\n"
            "This notebook displays saved descriptive figures. It uses 2023 event and lap data only; "
            "it does not fit or score a predictive model. The script's report contains the associated "
            "tables and explanations."
        ),
        nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'data').exists():\n"
            "    ROOT = ROOT.parent\n"
            "events = pd.read_csv(ROOT / 'data/processed/rebound_events_2023.csv')\n"
            "events = events.loc[events['target_evaluable'].astype(bool)].copy()\n"
            "canonical = pd.read_csv(ROOT / 'data/processed/canonical_laps_2023.csv')\n"
            "print(f'{len(events)} evaluable 2023 events; {len(canonical)} canonical laps')\n"
            "display(events[['race_name', 'driver_id', 'pit_in_lap', 'pit_out_lap', "
            "'target_pace_delta']].head())"
        ),
    ]
    explanations = {
        "eda_funnel.png": "The event funnel keeps prediction eligibility separate from target evaluability.",
        "eda_target_histogram.png": "This histogram describes the 2023 target distribution; it is not a model score.",
        "eda_compound_transition.png": "Transition boxes show descriptive target variation; groups below n=15 are not interpreted.",
        "eda_race_target.png": "Race-level boxes make circuit context visible and are sorted by median.",
        "eda_qatar_tyre_age.png": "Qatar is retained, with its forced-stop tyre-age distribution shown separately.",
        "eda_team_counts.png": "Counts show how evaluable events are distributed across teams.",
        "eda_driver_counts.png": "Counts show how evaluable events are distributed across drivers.",
        "eda_noise_residual_histogram.png": "Residuals after a descriptive quadratic stint curve summarize within-stint variation.",
        "eda_warmup_curve.png": "The lines show lap-time offsets from each pit-started stint's best clean lap.",
        "eda_degradation_compound.png": "Per-stint linear slopes are descriptive summaries, not predictions.",
        "eda_degradation_circuit.png": "Circuit-specific slope distributions show observed stint patterns.",
        "eda_clean_run_lengths.png": "Run lengths indicate how many clean next-lap samples meet history-window requirements.",
        "eda_gap_distribution.png": "The histogram describes on-track gaps on clean racing laps.",
        "eda_traffic_residuals.png": "Residual distributions are grouped by gap band and are descriptive associations only.",
    }
    for filename in figure_files:
        cells.append(nbformat.v4.new_markdown_cell(explanations.get(filename, "This figure is a descriptive 2023 EDA view.")))
        cells.append(
            nbformat.v4.new_code_cell(
                "display(Image(filename=str(ROOT / 'reports/figures' / "
                + repr(filename)
                + ")))"
            )
        )
    for index, cell in enumerate(cells):
        cell["id"] = f"eda-{index:02d}"
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    executed = client.execute()
    for cell in executed.cells:
        cell.metadata.pop("execution", None)
    nbformat.write(executed, NOTEBOOK_PATH)


def run_eda() -> dict[str, Any]:
    """Produce the 2023 report, all figures, and the executed teaching notebook."""
    events_all = read_csv_guarded(EVENTS_2023_PATH)
    events_all["target_evaluable"] = events_all["target_evaluable"].astype(bool)
    events = events_all.loc[events_all["target_evaluable"]].copy()
    if len(events_all) != EVENT_FUNNELS[2023]["eligible"] or len(events) != EVENT_FUNNELS[2023]["evaluable"]:
        raise AssertionError(
            f"2023 event counts do not match post-04R.1 expectations: "
            f"{len(events_all)} eligible, {len(events)} evaluable"
        )

    laps23 = read_csv_guarded(LAPS_2023_PATH)
    laps24 = read_csv_guarded(LAPS_2024_PATH)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    figure_files: list[str] = []
    sections: list[str] = []
    funnel_figure, funnel = _plot_funnel()
    figure_files.append("eda_funnel.png")
    sections.extend(
        [
            "## Part A — Event view (2023)",
            "",
            "### A1. Event funnel",
            "",
            funnel_figure,
            "",
            _markdown_table(funnel),
            "",
            "The 2023 pipeline contains 962 candidate stops and 833 verified tyre swaps. "
            "Of 433 eligible events, 391 have evaluable targets; the eligibility/evaluability distinction is preserved.",
            "",
        ]
    )

    target_figure, target_stats = _plot_target_distribution(events)
    figure_files.append("eda_target_histogram.png")
    target_table = pd.DataFrame(
        [
            {
                "Statistic": key,
                "Value": f"{int(value)}" if key == "n" else f"{float(value):.4f}",
            }
            for key, value in target_stats.items()
        ]
    )
    lookup = _event_lap_lookup(laps23)
    extremes = pd.concat(
        [
            events.nsmallest(10, "target_pace_delta", keep="first"),
            events.nlargest(10, "target_pace_delta", keep="first"),
        ],
        ignore_index=True,
    )
    extreme_rows = []
    for event in extremes.to_dict(orient="records"):
        series = pd.Series(event)
        assessment, rationale = _event_quality_assessment(series, lookup)
        extreme_rows.append(
            {
                "Tail": "Most negative" if event["target_pace_delta"] < 0 else "Most positive",
                "Race": event["race_name"],
                "Driver": event["driver_id"],
                "Pit laps": f"{int(event['pit_in_lap'])}->{int(event['pit_out_lap'])}",
                "Five lap times (s)": ", ".join(
                    _format_float(event[column], 3) for column, _ in EVENT_FIVE_LAPS
                ),
                "Target (s)": float(event["target_pace_delta"]),
                "Assessment": assessment,
                "Why": rationale,
            }
        )
    sections.extend(
        [
            "### A2. Target distribution and extremes",
            "",
            target_figure,
            "",
            _markdown_table(target_table, float_digits=4),
            "",
            "The target is the mean of the two post-out-lap times minus the mean of the three pre-pit times; "
            "negative values are faster post-stop averages. The extreme-event review below checks the five "
            "constituent laps against the canonical quality flags; a clean-data check is not proof of a physical explanation.",
            "",
            _markdown_table(pd.DataFrame(extreme_rows), float_digits=3),
            "",
        ]
    )

    transition_figure, transition_stats = _plot_compound_transitions(events)
    figure_files.append("eda_compound_transition.png")
    sections.extend(
        [
            "### A3. Old-to-new compound transitions",
            "",
            transition_figure,
            "",
            _markdown_table(transition_stats),
            "",
            "The boxes summarize evaluable target distributions by compound transition. "
            "Groups with fewer than 15 events are marked on the chart and are not interpreted.",
            "",
        ]
    )

    race_figure, race_stats, race_variance_share = _plot_race_targets(events)
    figure_files.append("eda_race_target.png")
    qatar_figure, qatar_ages, qatar_stats = _plot_qatar_age(events)
    figure_files.append("eda_qatar_tyre_age.png")
    qatar_reported_ages = pd.to_numeric(qatar_ages["old_tyre_age"], errors="coerce")
    qatar_over_cap = int(qatar_ages.loc[qatar_reported_ages.gt(18), "events"].sum())
    qatar_max_age = int(qatar_reported_ages.max())
    race_table = race_stats[["race_name", "n", "median", "iqr"]].rename(
        columns={"race_name": "Race", "n": "n", "median": "Target median (s)", "iqr": "Target IQR (s)"}
    )
    sections.extend(
        [
            "### A4. Race distributions and Qatar check",
            "",
            race_figure,
            "",
            _markdown_table(race_table),
            "",
            f"Race means account for {race_variance_share:.1%} of the population variance in the 391 evaluable targets, "
            "using the event-weighted between-race variance divided by total variance.",
            "",
            "Qatar's 30 evaluable events have target median "
            f"{qatar_stats['median']:.3f} s and IQR {qatar_stats['iqr']:.3f} s "
            f"(other races combined: n={qatar_stats['other_n']}, median "
            f"{qatar_stats['other_median']:.3f} s, IQR {qatar_stats['other_iqr']:.3f} s). "
            "Qatar had a mandatory maximum of 18 laps per tyre set, so its stops were forced rather than strategic; "
            "the events are retained.",
            "",
            qatar_figure,
            "",
            "Qatar old-tyre-age distribution:",
            "",
            _markdown_table(qatar_ages),
            "",
            f"The recorded ages range through {qatar_max_age} laps, with {qatar_over_cap} events above the stated 18-lap maximum; "
            "check tyre-age metadata semantics for those labels, while retaining the events.",
            "",
            "Qatar's target distribution looks "
            + (
                "different from the aggregate of other races by its median and/or IQR; this is a descriptive contrast, not a reason to exclude it."
                if abs(qatar_stats["median"] - qatar_stats["other_median"]) > 0.25
                or abs(qatar_stats["iqr"] - qatar_stats["other_iqr"]) > 0.25
                else "broadly similar to the aggregate of other races by median and IQR; this is a descriptive contrast, not a reason to exclude it."
            ),
            "",
        ]
    )

    input_results, scatter_figures = _plot_candidate_inputs(events, laps23)
    for figure in scatter_figures:
        figure_files.append(Path(figure.split("](")[1].rstrip(")")).name)
    input_summary = pd.DataFrame(
        [
            {"Feature": column, "n": count, "Spearman rho": rho}
            for column, _, _, count, rho in input_results
        ]
    )
    sections.extend(
        [
            "### A5. Candidate inputs and target associations",
            "",
        ]
    )
    for (_, label, _, count, rho), figure in zip(input_results, scatter_figures):
        sections.extend([f"#### {label}", "", figure, ""])
    sections.extend(
        [
            _markdown_table(input_summary),
            "",
            "Spearman correlations use pairwise-complete observations and are descriptive associations only. "
            "The race-context median is included only when at least one prior evaluable event exists in that race.",
            "",
        ]
    )

    yellow_summary = _plot_yellow_group(events)
    yellow_true = yellow_summary.loc[yellow_summary["pit_window_yellow"].eq(True)]
    yellow_false = yellow_summary.loc[yellow_summary["pit_window_yellow"].eq(False)]
    yellow_table = yellow_summary.rename(
        columns={"pit_window_yellow": "Pit-window yellow", "n": "n", "median": "Target median (s)"}
    )
    sections.extend(
        [
            "### A6. Fresh versus used replacement sets and pit-window yellow",
            "",
            _markdown_table(
                events.assign(
                    replacement_status=events["new_tyre_fresh"].map(
                        {True: "Fresh", False: "Used"}
                    ).fillna("Unknown")
                )
                .groupby("replacement_status")["target_pace_delta"]
                .agg(n="count", median="median")
                .reset_index()
                .rename(columns={"replacement_status": "Replacement set"})
            ),
            "",
            _markdown_table(yellow_table),
            "",
            (
                f"The yellow=True group has n={int(yellow_true.iloc[0]['n'])} and median "
                f"{yellow_true.iloc[0]['median']:.3f} s; interpretation is withheld because n<15. "
                if not yellow_true.empty and int(yellow_true.iloc[0]["n"]) < 15
                else "The yellow=True group is reported without causal interpretation. "
            )
            + (
                f"The yellow=False group has n={int(yellow_false.iloc[0]['n'])} and median "
                f"{yellow_false.iloc[0]['median']:.3f} s."
                if not yellow_false.empty
                else "There are no yellow=False events."
            ),
            "",
        ]
    )

    team_figure, team_counts = _plot_entity_counts(
        events, "team", "eda_team_counts.png", "2023 evaluable events by team"
    )
    driver_figure, driver_counts = _plot_entity_counts(
        events, "driver_id", "eda_driver_counts.png", "2023 evaluable events by driver"
    )
    figure_files.extend(["eda_team_counts.png", "eda_driver_counts.png"])
    teams_table = team_counts.rename_axis("Team").rename("Events").reset_index()
    teams_table["Share (%)"] = teams_table["Events"] / len(events) * 100
    teams_table["Over 15%"] = teams_table["Share (%)"].gt(15)
    drivers_table = driver_counts.rename_axis("Driver").rename("Events").reset_index()
    sections.extend(
        [
            "### A7. Team and driver representation",
            "",
            team_figure,
            "",
            _markdown_table(teams_table),
            "",
            driver_figure,
            "",
            _markdown_table(drivers_table),
            "",
            "The team table marks any team contributing more than 15% of evaluable events. "
            "Counts describe sample representation and do not imply performance differences.",
            "",
        ]
    )

    sections.extend(["## Part B — Lap view (2023)", ""])
    residuals, quadratic_laps, residuals_by_stint = _collect_quadratic_stints(laps23)
    residual_median = float(np.median(residuals))
    residual_mad = float(np.median(np.abs(residuals - residual_median)))
    residual_std = float(np.std(residuals, ddof=1))
    robust_sigma = 1.4826 * residual_mad
    target_noise = robust_sigma * float(np.sqrt(1 / 3 + 1 / 2))
    noise_figure = _plot_noise_floor(residuals)
    figure_files.append("eda_noise_residual_histogram.png")
    sections.extend(
        [
            "### B1. Descriptive within-stint noise floor",
            "",
            noise_figure,
            "",
            f"Quadratic fits: {len(residuals_by_stint)} stints with at least 8 clean laps; "
            f"{len(residuals)} residual laps. Residual standard deviation = {residual_std:.4f} s; "
            f"robust sigma (1.4826 x MAD) = {robust_sigma:.4f} s. "
            f"Implied noise for a 3-lap vs 2-lap average target = {target_noise:.4f} s.",
            "",
            "This is a descriptive residual benchmark after removing a smooth quadratic trend, not a model score. "
            "A future model's errors would also reflect real race variation and feature uncertainty, so this value is not a performance threshold.",
            "",
        ]
    )

    warmup_figure, warmup_summary = _plot_warmup(laps23)
    figure_files.append("eda_warmup_curve.png")
    sections.extend(
        [
            "### B2. Post-pit warm-up curve",
            "",
            warmup_figure,
            "",
            _markdown_table(warmup_summary.rename(columns={"compound": "Compound", "stint_lap_index": "Stint lap index", "n": "n", "median": "Median offset (s)"})),
            "",
            "Each point is the median clean-lap time minus that stint's best clean lap, for stints beginning with a pit stop. "
            "Point labels show the number of contributing laps for each compound and stint index.",
            "",
        ]
    )

    slopes = _collect_stint_slopes(laps23)
    compound_slope_figure, compound_slope_summary = _plot_slopes(
        slopes, "compound", "eda_degradation_compound.png",
        "Tyre compound (n stints shown)", "2023 descriptive stint slopes by compound",
    )
    circuit_slope_figure, circuit_slope_summary = _plot_slopes(
        slopes, "circuit_id", "eda_degradation_circuit.png",
        "Circuit (n stints shown)", "2023 descriptive stint slopes by circuit",
    )
    figure_files.extend(["eda_degradation_compound.png", "eda_degradation_circuit.png"])
    sections.extend(
        [
            "### B3. Descriptive degradation slopes",
            "",
            compound_slope_figure,
            "",
            _markdown_table(compound_slope_summary.rename(columns={"compound": "Compound", "n": "Stints", "median": "Median slope (s/lap)", "q25": "Q25", "q75": "Q75", "iqr": "IQR"})),
            "",
            circuit_slope_figure,
            "",
            _markdown_table(circuit_slope_summary.rename(columns={"circuit_id": "Circuit", "n": "Stints", "median": "Median slope (s/lap)", "q25": "Q25", "q75": "Q75", "iqr": "IQR"})),
            "",
            f"Slopes are ordinary descriptive lap-time trends for {len(slopes)} stints with at least 10 clean laps. "
            "The boxes show observed distributions only and are not predictions of future pace.",
            "",
        ]
    )

    runs = _clean_run_lengths(laps23)
    run_figure, sequence_counts = _plot_run_lengths(runs)
    figure_files.append("eda_clean_run_lengths.png")
    sections.extend(
        [
            "### B4. Clean-run lengths and sequence coverage",
            "",
            run_figure,
            "",
            f"Clean runs: {len(runs)}. Clean next-lap samples with 5, 8, and 10 immediately preceding clean laps "
            f"in the same stint: {sequence_counts[5]:,}, {sequence_counts[8]:,}, and {sequence_counts[10]:,}, respectively.",
            "",
            "A run of length L contributes max(L-history, 0) next-lap samples for the stated history length. "
            "This convention counts a target lap only when all preceding history laps are clean and consecutive.",
            "",
        ]
    )

    gap_figure, traffic_figure, traffic_summary = _plot_traffic(laps23, quadratic_laps)
    figure_files.extend(["eda_gap_distribution.png", "eda_traffic_residuals.png"])
    sections.extend(
        [
            "### B5. Traffic",
            "",
            gap_figure,
            "",
            traffic_figure,
            "",
            _markdown_table(traffic_summary.rename(columns={"traffic_band": "Gap band", "n": "n", "median": "Median lap-time residual (s)"})),
            "",
            "Gap values are shown for clean laps with an earlier line crossing available. "
            "Residuals compare clean-lap times with the within-stint quadratic curve fitted for stints with at least 8 clean laps, then group as <1.0 s, 1.0-2.0 s, and >2.0 s; these are associations, not causes.",
            "",
        ]
    )

    sections.extend(["## Part C — 2024 structural comparison", ""])
    structural_rows, fail_rows, missing = _structural_summary(laps23, laps24)
    funnel_rows = []
    for season in (2023, 2024):
        for stage, count in EVENT_FUNNELS[season].items():
            funnel_rows.append({"Season": season, "Funnel stage": stage.title(), "Events": count})
    funnel_frame = pd.DataFrame(funnel_rows).pivot(
        index="Funnel stage", columns="Season", values="Events"
    ).reset_index()
    funnel_frame.columns.name = None
    funnel_order = ["Candidates", "Verified", "Eligible", "Evaluable"]
    funnel_frame = funnel_frame.set_index("Funnel stage").reindex(funnel_order).reset_index()
    fail_pivot = pd.DataFrame(fail_rows).pivot(
        index="First-failure reason", columns="Season", values="Rows"
    ).fillna(0).astype(int).reset_index()
    fail_pivot.columns.name = None
    missing = missing.fillna(0)
    sections.extend(
        [
            _markdown_table(structural_rows.rename(columns={"Season": "Season", "Canonical rows": "Rows", "Clean laps": "Clean laps", "Clean-lap share": "Clean-lap share"})),
            "",
            "The comparison uses canonical row counts, clean-lap counts, and their share only; it does not calculate 2024 pace or target distributions.",
            "",
            "Event funnel counts (structural categories):",
            "",
            _markdown_table(funnel_frame),
            "",
            "First `clean_fail_reason` counts:",
            "",
            _markdown_table(fail_pivot),
            "",
            "Canonical-column missing-value rates (%):",
            "",
            _markdown_table(missing, float_digits=2),
            "",
            "For 2024, only structural categories and nullness were summarized; no 2024 target values, lap-time distributions, or pace plots were produced.",
            "",
            "## Open questions for modelling",
            "",
            "- Which baseline should the student compare first against a sequence model?",
            "- Which pre-cutoff inputs remain useful after controlling for race context?",
            "- How should tyre age be represented across compounds and stint stages?",
            "- Do traffic associations persist when grouped by circuit and race phase?",
            "- Which clean-history window length offers a useful coverage-versus-context trade-off?",
            "",
        ]
    )

    report_header = [
        "# REBOUND Phase 06 — Exploratory Data Analysis",
        "",
        "2023 target and lap-time analysis only; 2024 is limited to structural completeness and category counts. "
        "No 2025 or 2026 data were opened. No predictive model, baseline, or target score was fitted.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report_header + sections), encoding="utf-8")

    figure_files = list(dict.fromkeys(figure_files))
    _write_notebook(figure_files)
    return {
        "events": len(events),
        "figures": len(figure_files),
        "figure_files": figure_files,
        "residual_std_s": residual_std,
        "robust_sigma_s": robust_sigma,
        "noise_implied_s": target_noise,
        "sequence_counts": sequence_counts,
        "report": REPORT_PATH,
        "notebook": NOTEBOOK_PATH,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic REBOUND Phase 06 EDA outputs.")
    parser.add_argument("--check-input", type=Path, help="Validate a prospective input path without reading it.")
    args = parser.parse_args()
    if args.check_input is not None:
        validate_input_path(args.check_input)
        print(f"Allowed Phase 06 input: {args.check_input}")
        return
    result = run_eda()
    print(
        f"Phase 06 EDA complete: {result['events']} evaluable 2023 events; "
        f"{result['figures']} figures; robust sigma={result['robust_sigma_s']:.4f} s; "
        f"report={result['report'].relative_to(ROOT)}; notebook={result['notebook'].relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
