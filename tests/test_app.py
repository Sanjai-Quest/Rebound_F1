import builtins
import os
from pathlib import Path

import pandas as pd
import pytest

from app.data_access import (
    load_app_data,
    load_frozen_huber_model,
    load_what_if_features,
)
from app.what_if import COMPOUND_ORDER, apply_what_if_changes


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PAGE_FILES = (
    "pit_wall.py",
    "replay.py",
    "season_results.py",
    "what_if.py",
    "how_we_know.py",
    "why_lstm.py",
)


@pytest.mark.parametrize("filename", PAGE_FILES)
def test_each_streamlit_page_renders_without_exceptions(filename):
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(str(APP / "pages" / filename), default_timeout=60).run()
    assert not app_test.exception


def test_main_router_renders_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not app_test.exception
    assert any(button.label == "Open Spot on" for button in app_test.button)


def test_featured_button_opens_the_selected_replay():
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    next(button for button in app_test.button if button.label == "Open Spot on").click()
    app_test.run()
    assert not app_test.exception
    assert any(box.label == "Season" for box in app_test.selectbox)


def test_runtime_sources_do_not_name_pipeline_or_holdout_folders():
    runtime_files = [
        APP / "streamlit_app.py",
        APP / "data_access.py",
        APP / "presentation.py",
        APP / "what_if.py",
        *(APP / "pages" / filename for filename in PAGE_FILES),
    ]
    forbidden = ("data/raw", "data/processed", "data/holdout")
    for path in runtime_files:
        contents = path.read_text(encoding="utf-8").lower().replace("\\", "/")
        assert not any(token in contents for token in forbidden), path.name


def test_runtime_loaders_never_open_pipeline_or_holdout_paths(monkeypatch):
    original_open = builtins.open
    original_path_open = Path.open

    def guard(path):
        if isinstance(path, (str, os.PathLike)):
            parts = [part.lower() for part in Path(path).parts]
            forbidden = (("data", "raw"), ("data", "processed"), ("data", "holdout"))
            assert not any(
                any(parts[index : index + 2] == pair for index in range(len(parts) - 1))
                for pair in forbidden
            ), f"Forbidden runtime read: {path}"

    def guarded_open(path, *args, **kwargs):
        guard(path)
        return original_open(path, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        guard(self)
        return original_path_open(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    load_app_data.clear()
    load_what_if_features.clear()
    load_frozen_huber_model.clear()
    bundle = load_app_data()
    features = load_what_if_features()
    model = load_frozen_huber_model()
    assert len(bundle["stops"]) == 1070
    assert len(features) == 254
    assert model.coef_ is not None


def test_new_compound_updates_all_dependent_features():
    features = pd.read_csv(
        APP / "data" / "what_if_features.csv",
        dtype={"event_id": "string"},
    ).drop(columns=["event_id"]).iloc[[0]]
    old_order = int(features.iloc[0]["old_compound_ord"])
    current_new_order = int(features.iloc[0]["new_compound_ord"])
    new_compound = next(
        name for name, ordinal in COMPOUND_ORDER.items() if ordinal != current_new_order
    )
    changed = apply_what_if_changes(
        features,
        old_tyre_age=int(features.iloc[0]["old_tyre_age"]),
        new_compound=new_compound,
        track_temp=float(features.iloc[0]["track_temp"]),
    )
    new_order = COMPOUND_ORDER[new_compound]
    assert changed.iloc[0]["new_compound_ord"] == new_order
    assert changed.iloc[0]["compound_step"] == new_order - old_order
    assert changed.iloc[0]["new_is_soft"] == float(new_compound == "SOFT")
    assert changed.iloc[0]["new_is_medium"] == float(new_compound == "MEDIUM")
    assert changed.iloc[0]["new_is_hard"] == float(new_compound == "HARD")
    old_compound = {value: key for key, value in COMPOUND_ORDER.items()}[old_order]
    assert changed.iloc[0]["same_compound"] == float(new_compound == old_compound)
