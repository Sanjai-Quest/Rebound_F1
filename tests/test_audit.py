import copy
import json

from src.validation.audit import SPLIT_PATH, check_split_manifest


def test_split_audit_accepts_generated_manifest():
    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    passed, detail = check_split_manifest(manifest)
    assert passed, detail


def test_split_audit_fails_on_corrupted_fold_fixture():
    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    corrupted = copy.deepcopy(manifest)
    corrupted["cv_2023_by_race"][0]["train"]["2023"].append(
        corrupted["cv_2023_by_race"][0]["evaluate"]["2023"][0]
    )
    passed, detail = check_split_manifest(corrupted)
    assert not passed
    assert "overlap" in detail
