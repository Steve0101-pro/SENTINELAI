from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features.transactions import FEATURE_COLUMNS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_drift_report(reference_path: Path, current_path: Path, output_dir: Path) -> dict[str, object]:
    if not reference_path.is_file() or not current_path.is_file():
        raise FileNotFoundError("Both reference and current engineered Parquet datasets are required")
    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)
    missing = sorted(set(FEATURE_COLUMNS).difference(reference.columns) | set(FEATURE_COLUMNS).difference(current.columns))
    if missing:
        raise ValueError(f"Drift datasets are missing engineered feature columns: {missing}")
    if reference.empty or current.empty:
        raise ValueError("Drift datasets must both contain rows")
    reference = reference.loc[:, FEATURE_COLUMNS]
    current = current.loc[:, FEATURE_COLUMNS]
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError as error:
        raise RuntimeError("Install the pinned evidently dependency to build a drift report") from error

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_dir / "latest.html"))
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features": list(FEATURE_COLUMNS),
        "reference_sha256": _sha256(reference_path),
        "current_sha256": _sha256(current_path),
        "report": report.as_dict(),
        "interpretation": "Review latest.html; this report is informational and is not an approval or deployment gate.",
    }
    (output_dir / "latest.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    return {key: value for key, value in metadata.items() if key != "report"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an Evidently data drift report for engineered synthetic features")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/monitoring/drift"))
    args = parser.parse_args()
    print(json.dumps(run_drift_report(args.reference.resolve(), args.current.resolve(), args.output_dir.resolve()), indent=2))


if __name__ == "__main__":
    main()
