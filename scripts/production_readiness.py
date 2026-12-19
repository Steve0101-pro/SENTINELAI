import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "ulb"
BASELINE_MODEL = PROJECT_ROOT / "artifacts" / "models" / "logistic_regression_ulb.joblib"
BASELINE_REPORT = PROJECT_ROOT / "artifacts" / "metrics" / "logistic_regression_ulb.json"
RANDOM_FOREST_MODEL = PROJECT_ROOT / "artifacts" / "models" / "random_forest_ulb.joblib"
RANDOM_FOREST_REPORT = PROJECT_ROOT / "artifacts" / "metrics" / "random_forest_ulb.json"
PRODUCTION_EVIDENCE = PROJECT_ROOT / "docs" / "governance" / "production-evidence.json"
OUTPUT_JSON = PROJECT_ROOT / "artifacts" / "reports" / "production_approval.json"
OUTPUT_MARKDOWN = PROJECT_ROOT / "artifacts" / "reports" / "production_approval.md"
API_KEY_ENV = "SENTINELAI_API_KEY"
REQUIRED_PRODUCTION_EVIDENCE = {
    "azure_deployment": "Production Azure deployment and environment configuration",
    "key_vault": "Secret storage, access policy, and key rotation through an approved secret manager",
    "tls_ingress": "TLS, ingress, network boundaries, and API access restrictions",
    "independent_security_review": "Independent security assessment and remediation evidence",
    "load_and_resilience": "Load, availability, and failure-recovery test results",
    "monitoring_alerting": "Production health, model, and data monitoring with tested alerts",
    "incident_response_rollback": "Approved incident response, rollback, and ownership procedures",
    "representative_data": "Domain-representative data validation for the intended deployment population",
    "fresh_holdout": "Fresh, independent holdout evaluation not used for model selection",
    "feature_parity": "Verified parity between online feature generation and model-training features",
    "approved_risk_policy": "Business-approved fraud loss, false-positive, and operating-threshold policy",
}

METRIC_THRESHOLDS = {
    "precision": 0.90,
    "recall": 0.60,
    "f1": 0.75,
    "roc_auc": 0.95,
    "pr_auc": 0.70,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def check_split_hashes() -> dict[str, Any]:
    manifest_path = SPLIT_DIR / "manifest.json"
    result: dict[str, Any] = {
        "passed": False,
        "manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
        "manifest_sha256": None,
        "splits": {},
    }
    if not manifest_path.is_file():
        result["error"] = "ULB split manifest is missing"
        return result

    try:
        manifest = read_json(manifest_path)
        result["manifest_sha256"] = sha256_file(manifest_path)
        splits = manifest.get("splits")
        if not isinstance(splits, dict):
            raise ValueError("Manifest does not contain a splits object")
        for split_name in ("train", "validation", "test"):
            split_path = SPLIT_DIR / f"{split_name}.csv"
            entry = splits.get(split_name)
            expected_hash = entry.get("sha256") if isinstance(entry, dict) else None
            actual_hash = sha256_file(split_path) if split_path.is_file() else None
            passed = (
                isinstance(expected_hash, str)
                and len(expected_hash) == 64
                and actual_hash == expected_hash
            )
            result["splits"][split_name] = {
                "path": str(split_path.relative_to(PROJECT_ROOT)),
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "passed": passed,
            }
    except (OSError, json.JSONDecodeError, ValueError) as error:
        result["error"] = str(error)
        return result

    result["passed"] = len(result["splits"]) == 3 and all(
        split["passed"] for split in result["splits"].values()
    )
    return result


def check_baseline_artifacts(split_manifest_sha256: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "passed": False,
        "model_path": str(BASELINE_MODEL.relative_to(PROJECT_ROOT)),
        "model_sha256": None,
        "report_path": str(BASELINE_REPORT.relative_to(PROJECT_ROOT)),
        "report_sha256": None,
        "model_hash_matches_report": False,
        "split_manifest_hash_matches_report": False,
    }
    if not BASELINE_REPORT.is_file():
        result["error"] = "Baseline metrics report is missing"
        return result

    try:
        report = read_json(BASELINE_REPORT)
        result["report_sha256"] = sha256_file(BASELINE_REPORT)
        result["model_sha256"] = (
            sha256_file(BASELINE_MODEL) if BASELINE_MODEL.is_file() else None
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        result["error"] = str(error)
        return result

    model_metadata = report.get("model_artifact")
    report_model_hash = (
        model_metadata.get("sha256") if isinstance(model_metadata, dict) else None
    )
    result["model_hash_matches_report"] = (
        result["model_sha256"] is not None
        and result["model_sha256"] == report_model_hash
    )
    result["split_manifest_hash_matches_report"] = (
        split_manifest_sha256 is not None
        and report.get("source_split_manifest_sha256") == split_manifest_sha256
    )
    result["passed"] = (
        result["model_hash_matches_report"]
        and result["split_manifest_hash_matches_report"]
    )
    if result["model_sha256"] is None:
        result["error"] = "Baseline model artifact is missing"
    return result


def check_metrics() -> dict[str, Any]:
    result: dict[str, Any] = {"passed": False, "metrics": {}}
    try:
        report = read_json(BASELINE_REPORT)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        result["error"] = str(error)
        return result

    test_section = report.get("test")
    test_metrics = (
        test_section.get("selected_threshold")
        if isinstance(test_section, dict)
        else None
    )
    if not isinstance(test_metrics, dict):
        test_metrics = {}
    metric_sources = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "pr_auc_average_precision",
    }
    for metric, threshold in METRIC_THRESHOLDS.items():
        value = test_metrics.get(metric_sources[metric])
        valid_number = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
        result["metrics"][metric] = {
            "value": value if valid_number else None,
            "minimum": threshold,
            "passed": valid_number and value >= threshold,
        }
    result["passed"] = all(
        entry["passed"] for entry in result["metrics"].values()
    )
    return result


def check_model_comparison(
    split_manifest_sha256: str | None,
) -> dict[str, Any]:
    candidates = {
        "logistic_regression": (BASELINE_MODEL, BASELINE_REPORT),
        "random_forest": (RANDOM_FOREST_MODEL, RANDOM_FOREST_REPORT),
    }
    results: dict[str, Any] = {}
    for candidate_name, (model_path, report_path) in candidates.items():
        candidate: dict[str, Any] = {
            "passed": False,
            "model_path": str(model_path.relative_to(PROJECT_ROOT)),
            "report_path": str(report_path.relative_to(PROJECT_ROOT)),
        }
        try:
            report = read_json(report_path)
            model_metadata = report.get("model_artifact")
            report_model_hash = (
                model_metadata.get("sha256")
                if isinstance(model_metadata, dict)
                else None
            )
            actual_model_hash = sha256_file(model_path) if model_path.is_file() else None
            candidate["model_hash_matches_report"] = (
                actual_model_hash is not None and actual_model_hash == report_model_hash
            )
            candidate["split_manifest_hash_matches"] = (
                split_manifest_sha256 is not None
                and report.get("source_split_manifest_sha256") == split_manifest_sha256
            )
            candidate["split_manifest_sha256"] = report.get(
                "source_split_manifest_sha256"
            )
            candidate["validation_metrics"] = (
                report.get("validation", {}).get("selected_threshold", {})
            )
            candidate["test_metrics"] = (
                report.get("test", {}).get("selected_threshold", {})
            )
            candidate["passed"] = (
                candidate["model_hash_matches_report"]
                and candidate["split_manifest_hash_matches"]
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            candidate["error"] = str(error)
        results[candidate_name] = candidate

    return {
        "passed": all(candidate["passed"] for candidate in results.values()),
        "candidates": results,
        "test_metrics_use_for_model_selection": "prohibited",
    }


def check_holdout_independence(
    model_comparison: dict[str, Any],
    production_evidence: dict[str, Any],
) -> dict[str, Any]:
    candidates = model_comparison.get("candidates", {})
    split_hashes = {
        candidate.get("split_manifest_sha256")
        for candidate in candidates.values()
        if isinstance(candidate, dict)
        and candidate.get("passed")
        and isinstance(candidate.get("split_manifest_sha256"), str)
    }
    candidate_count = sum(
        1
        for candidate in candidates.values()
        if isinstance(candidate, dict) and candidate.get("passed")
    )
    fresh_holdout = production_evidence["controls"]["fresh_holdout"]
    return {
        "passed": fresh_holdout["passed"],
        "reason": None if fresh_holdout["passed"] else (
            "Logistic Regression and Random Forest were both evaluated on the "
            "same ULB test split. A fresh independent holdout with reviewed "
            "evidence is required."
        ),
        "candidate_reports_checked": candidate_count,
        "candidate_reports_share_split_manifest": (
            candidate_count > 1 and len(split_hashes) == 1
        ),
        "fresh_independent_holdout_reported": fresh_holdout["passed"],
    }


def check_production_evidence() -> dict[str, Any]:
    try:
        evidence_path = str(PRODUCTION_EVIDENCE.relative_to(PROJECT_ROOT))
    except ValueError:
        evidence_path = str(PRODUCTION_EVIDENCE)
    result: dict[str, Any] = {
        "passed": False,
        "evidence_path": evidence_path,
        "controls": {},
    }
    try:
        evidence = read_json(PRODUCTION_EVIDENCE)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        result["error"] = str(error)
        evidence = {}

    for control_id, description in REQUIRED_PRODUCTION_EVIDENCE.items():
        entry = evidence.get(control_id)
        if not isinstance(entry, dict):
            entry = {}
        status_value = entry.get("status")
        evidence_reference = entry.get("evidence")
        verified_by = entry.get("verified_by")
        verified = (
            status_value == "verified"
            and isinstance(evidence_reference, str)
            and bool(evidence_reference.strip())
            and isinstance(verified_by, str)
            and bool(verified_by.strip())
        )
        result["controls"][control_id] = {
            "description": description,
            "passed": verified,
            "status": status_value if isinstance(status_value, str) else "not_verified",
            "evidence": evidence_reference if isinstance(evidence_reference, str) else None,
            "verified_by": verified_by if isinstance(verified_by, str) else None,
        }
    result["passed"] = all(
        control["passed"] for control in result["controls"].values()
    )
    return result


def check_imports(module_names: tuple[str, ...]) -> dict[str, Any]:
    modules: dict[str, dict[str, Any]] = {}
    for module_name in module_names:
        try:
            importlib.import_module(module_name)
            modules[module_name] = {"passed": True}
        except (ImportError, OSError) as error:
            modules[module_name] = {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
    return {
        "passed": all(module["passed"] for module in modules.values()),
        "modules": modules,
    }


def describe_blockers(checks: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    split_check = checks["ulb_split_hashes"]
    if not split_check["passed"]:
        if split_check.get("error"):
            blockers.append(f"ULB split hashes: {split_check['error']}")
        for split_name, split in split_check["splits"].items():
            if not split["passed"]:
                blockers.append(f"ULB {split_name} split hash is missing or mismatched")

    baseline_check = checks["baseline_model_report_hashes"]
    if not baseline_check["passed"]:
        if baseline_check.get("error"):
            blockers.append(f"Baseline artifacts: {baseline_check['error']}")
        if not baseline_check["model_hash_matches_report"]:
            blockers.append("Baseline model hash is missing or does not match its report")
        if not baseline_check["split_manifest_hash_matches_report"]:
            blockers.append("Baseline report does not match the current ULB split manifest")

    test_check = checks["test_suite"]
    if not test_check["passed"]:
        test_failure = test_check.get("error")
        if test_failure is None:
            test_failure = f"exit code {test_check.get('exit_code')}"
        blockers.append(f"Test suite failed: {test_failure}")

    for check_name in ("pyarrow_native_imports", "feast_import"):
        import_check = checks[check_name]
        for module_name, module in import_check["modules"].items():
            if not module["passed"]:
                blockers.append(
                    f"{module_name} import failed: "
                    f"{module.get('error', 'import check failed')}"
                )

    key_check = checks["api_key_strength"]
    if not key_check["passed"]:
        blockers.append(
            f"Required environment variable {key_check['environment_variable']} "
            "is unset, blank, or shorter than the API's 32-character minimum"
        )

    metric_check = checks["baseline_metrics"]
    if not metric_check["passed"]:
        if metric_check.get("error"):
            blockers.append(f"Baseline metrics: {metric_check['error']}")
        for metric_name, metric in metric_check["metrics"].items():
            if not metric["passed"]:
                blockers.append(
                    f"Baseline {metric_name} is {metric['value']}; "
                    f"minimum is {metric['minimum']}"
                )

    comparison_check = checks["model_comparison"]
    if not comparison_check["passed"]:
        for candidate_name, candidate in comparison_check["candidates"].items():
            if not candidate["passed"]:
                blockers.append(
                    f"{candidate_name.replace('_', ' ').title()} model/report "
                    "hashes or split-manifest provenance are missing or mismatched"
                )

    holdout_check = checks["holdout_independence"]
    if not holdout_check["passed"]:
        blockers.append(holdout_check["reason"])

    evidence_check = checks["production_evidence"]
    if not evidence_check["passed"]:
        for control_id, control in evidence_check["controls"].items():
            if not control["passed"]:
                blockers.append(
                    f"Production evidence missing or unverified: "
                    f"{control['description']}"
                )
    return blockers


def check_test_suite() -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-o", "addopts=", "-q"]
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "command": "python -m pytest -o addopts= -q",
            "error": "Test suite exceeded the 900-second timeout",
        }
    except OSError as error:
        return {
            "passed": False,
            "command": "python -m pytest -o addopts= -q",
            "error": f"Could not run test suite: {error}",
        }

    return {
        "passed": completed.returncode == 0,
        "command": "python -m pytest -o addopts= -q",
        "exit_code": completed.returncode,
        "summary": next(
            (
                line.strip()
                for line in reversed(
                    (completed.stdout + "\n" + completed.stderr).splitlines()
                )
                if any(
                    marker in line
                    for marker in (" passed", " failed", " error", " skipped")
                )
            ),
            None,
        ),
    }


def format_summary(approval: dict[str, Any]) -> str:
    status = approval["decision"]
    lines = [
        f"# Production readiness: {status}",
        "",
        f"Generated: {approval['generated_at_utc']}",
        "",
        "This is a machine readiness result, not formal production approval.",
        "",
        "Test-set metrics below are holdout evidence only and must not be used "
        "to choose or tune a model.",
        "",
        "## Checks",
        "",
    ]
    for name, check in approval["checks"].items():
        lines.append(f"- **{name.replace('_', ' ').title()}:** "
                     f"{'PASS' if check['passed'] else 'FAIL'}")
    comparison = approval["checks"]["model_comparison"]
    lines.extend(["", "## Candidate metrics", "",
                  "| Candidate | Validation F1 | Validation PR-AUC | Test F1 | Test PR-AUC |",
                  "|---|---:|---:|---:|---:|"])
    for candidate_name, candidate in comparison["candidates"].items():
        validation = candidate.get("validation_metrics", {})
        test = candidate.get("test_metrics", {})
        lines.append(
            f"| {candidate_name.replace('_', ' ').title()} "
            f"| {validation.get('f1', 'unavailable')} "
            f"| {validation.get('pr_auc_average_precision', 'unavailable')} "
            f"| {test.get('f1', 'unavailable')} "
            f"| {test.get('pr_auc_average_precision', 'unavailable')} |"
        )
    lines.extend([
        "",
        "The test results are not a valid basis for selecting between these "
        "candidates because both were evaluated on the same ULB test split. "
        "A fresh independent holdout is required.",
    ])
    if approval["blockers"]:
        lines.extend(["", "## Blockers", ""])
        lines.extend(f"- {blocker}" for blocker in approval["blockers"])
    lines.extend(
        [
            "",
            "## Human approval",
            "",
            "Not granted. `approved` remains `false`; an authorized approver must "
            "record approval through the formal governance process.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    split_check = check_split_hashes()
    baseline_check = check_baseline_artifacts(split_check["manifest_sha256"])
    metric_check = check_metrics()
    comparison_check = check_model_comparison(split_check["manifest_sha256"])
    production_evidence_check = check_production_evidence()
    checks: dict[str, Any] = {
        "ulb_split_hashes": split_check,
        "baseline_model_report_hashes": baseline_check,
        "test_suite": check_test_suite(),
        "pyarrow_native_imports": check_imports(
            ("pyarrow", "numpy", "pandas", "scipy", "sklearn")
        ),
        "feast_import": check_imports(("feast",)),
        "api_key_strength": {
            "passed": len(os.environ.get(API_KEY_ENV, "").strip()) >= 32,
            "environment_variable": API_KEY_ENV,
            "minimum_length": 32,
        },
        "baseline_metrics": metric_check,
        "model_comparison": comparison_check,
        "holdout_independence": check_holdout_independence(
            comparison_check, production_evidence_check
        ),
        "production_evidence": production_evidence_check,
    }

    blockers = describe_blockers(checks)
    approval: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "GO" if not blockers else "NO-GO",
        "formal_approval": False,
        "human_approval": {
            "approved": False,
            "approver": None,
            "approved_at": None,
        },
        "checks": checks,
        "blockers": blockers,
    }
    atomic_write(OUTPUT_JSON, json.dumps(approval, indent=2) + "\n")
    atomic_write(OUTPUT_MARKDOWN, format_summary(approval))
    print(f"{approval['decision']}: wrote {OUTPUT_JSON.relative_to(PROJECT_ROOT)}")
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
