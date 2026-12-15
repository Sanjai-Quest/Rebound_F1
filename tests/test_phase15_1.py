import numpy as np
import pandas as pd

from experiments.run_phase13_5 import fit_event_models
from experiments.run_phase15 import negative_outlap_audit
from src.models.persistence import load_model


def test_setup_b_huber_and_mlp_still_reproduce_saved_predictions():
    huber, mlp_models, _, _, _, _, _, X_2024, _, meta_2024 = fit_event_models()
    expected = (
        pd.read_csv("results/phase13_predictions_setupB.csv")
        .set_index("event_id")
        .loc[meta_2024["event_id"].astype(str)]
    )
    expected_huber = expected["huber_ridge"].to_numpy(dtype=float)
    expected_mlp = expected["mlp"].to_numpy(dtype=float)

    huber_maximum = np.max(np.abs(huber.predict(X_2024) - expected_huber))
    ensemble_prediction = np.mean(
        np.vstack([model.predict(X_2024) for model in mlp_models]),
        axis=0,
    )
    mlp_maximum = np.max(np.abs(ensemble_prediction - expected_mlp))
    saved_mlp = load_model("models/setupB/MLP")
    seed_zero_maximum = np.max(
        np.abs(
            mlp_models[0].predict(X_2024)
            - saved_mlp.members[0].predict(X_2024)
        )
    )

    assert huber_maximum < 1e-15
    assert mlp_maximum < 1e-15
    assert seed_zero_maximum < 1e-15


def test_negative_outlap_audit_lists_full_prior_stints_without_filtering():
    events, laps = negative_outlap_audit()

    assert set(events["event_id"]) == {
        "2024_monaco_grand_prix_BOT_pit_15_16",
        "2024_monaco_grand_prix_SAR_pit_57_58",
    }
    bottas_laps = laps["2024_monaco_grand_prix_BOT_pit_15_16"]
    sargeant_laps = laps["2024_monaco_grand_prix_SAR_pit_57_58"]
    assert [row["lap_number"] for row in bottas_laps] == list(range(2, 16))
    assert [row["lap_number"] for row in sargeant_laps] == list(range(2, 58))
    assert "SC/VSC" in bottas_laps[0]["flags"]
    assert "yellow" in sargeant_laps[49]["flags"]
