import json

from scripts import production_readiness


def _write_evidence(path, status):
    evidence = {
        control_id: {
            "status": status,
            "evidence": "reviewed evidence reference" if status == "verified" else None,
            "verified_by": "test reviewer" if status == "verified" else None,
        }
        for control_id in production_readiness.REQUIRED_PRODUCTION_EVIDENCE
    }
    path.write_text(json.dumps(evidence), encoding="utf-8")


def test_production_evidence_fails_when_controls_are_not_verified(tmp_path, monkeypatch):
    evidence_path = tmp_path / "production-evidence.json"
    _write_evidence(evidence_path, "not_verified")
    monkeypatch.setattr(production_readiness, "PRODUCTION_EVIDENCE", evidence_path)

    result = production_readiness.check_production_evidence()

    assert not result["passed"]
    assert all(not control["passed"] for control in result["controls"].values())


def test_production_evidence_requires_a_reviewer_and_evidence_reference(
    tmp_path, monkeypatch
):
    evidence_path = tmp_path / "production-evidence.json"
    evidence = {
        control_id: {
            "status": "verified",
            "evidence": "reviewed evidence reference",
            "verified_by": "test reviewer",
        }
        for control_id in production_readiness.REQUIRED_PRODUCTION_EVIDENCE
    }
    evidence["key_vault"]["evidence"] = None
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    monkeypatch.setattr(production_readiness, "PRODUCTION_EVIDENCE", evidence_path)

    result = production_readiness.check_production_evidence()

    assert not result["passed"]
    assert not result["controls"]["key_vault"]["passed"]


def test_production_evidence_passes_only_with_complete_attestations(
    tmp_path, monkeypatch
):
    evidence_path = tmp_path / "production-evidence.json"
    _write_evidence(evidence_path, "verified")
    monkeypatch.setattr(production_readiness, "PRODUCTION_EVIDENCE", evidence_path)

    result = production_readiness.check_production_evidence()

    assert result["passed"]
    assert all(control["passed"] for control in result["controls"].values())


def test_holdout_requires_a_reviewed_fresh_evaluation():
    comparison = {
        "candidates": {
            "logistic_regression": {
                "passed": True,
                "split_manifest_sha256": "same-holdout",
            },
            "random_forest": {
                "passed": True,
                "split_manifest_sha256": "same-holdout",
            },
        }
    }
    evidence = {"controls": {"fresh_holdout": {"passed": False}}}

    result = production_readiness.check_holdout_independence(comparison, evidence)

    assert not result["passed"]
    assert result["candidate_reports_share_split_manifest"]

    evidence["controls"]["fresh_holdout"]["passed"] = True
    verified_result = production_readiness.check_holdout_independence(
        comparison, evidence
    )
    assert verified_result["passed"]
