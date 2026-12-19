import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.ulb import load_ulb_dataset
from ml.preprocessing.ulb import prepare_ulb_splits


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, writer: Callable[[TextIO], None]) -> None:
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
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and chronologically prepare ULB fraud data"
    )
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "ml/data/raw/creditcard.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "ml/data/processed/ulb"
    )
    args = parser.parse_args()

    source = args.input.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {output_dir}")

    dataset = load_ulb_dataset(source)
    splits = prepare_ulb_splits(dataset)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        partition = getattr(splits, name)
        atomic_write(
            output_dir / f"{name}.csv",
            lambda handle, data=partition: data.to_csv(handle, index=False),
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(source),
            "sha256": sha256_file(source),
        },
        "schema": {
            "features": [
                "Time",
                *[f"V{index}" for index in range(1, 29)],
                "Amount",
            ],
            "target": "Class",
        },
        "rows": len(dataset),
        "fraud_count": int(dataset["Class"].sum()),
        "fraud_rate": float(dataset["Class"].mean()),
        "split_method": "chronological; identical timestamps remain in one split",
        "requested_fractions": {
            "train": 0.7,
            "validation": 0.15,
            "test": 0.15,
        },
        "scaled_features": splits.scaler,
        "splits": {
            name: {
                "rows": len(partition),
                "fraud_count": int(partition["Class"].sum()),
                "time_min": float(
                    partition["Time"].min() * splits.scaler["Time"]["scale"]
                    + splits.scaler["Time"]["mean"]
                ),
                "time_max": float(
                    partition["Time"].max() * splits.scaler["Time"]["scale"]
                    + splits.scaler["Time"]["mean"]
                ),
                "fraud_rate": float(partition["Class"].mean()),
                "sha256": sha256_file(output_dir / f"{name}.csv"),
            }
            for name, partition in (
                ("train", splits.train),
                ("validation", splits.validation),
                ("test", splits.test),
            )
        },
    }
    atomic_write(
        output_dir / "manifest.json",
        lambda handle: handle.write(json.dumps(manifest, indent=2) + "\n"),
    )
    print(f"Prepared {len(dataset)} ULB rows in {output_dir}")


if __name__ == "__main__":
    main()
