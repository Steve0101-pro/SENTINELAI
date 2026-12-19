import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ml.data.ulb import ULB_COLUMNS, load_ulb_dataset, validate_ulb_dataset
from ml.preprocessing.ulb import prepare_ulb_splits


def sample_frame(rows: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            **{"Time": list(range(rows))},
            **{f"V{index}": [float(index)] * rows for index in range(1, 29)},
            "Amount": [float(index * 10) for index in range(rows)],
            "Class": [int(index % 5 == 0) for index in range(rows)],
        }
    )[ULB_COLUMNS]


def test_validate_ulb_dataset_normalizes_target_type() -> None:
    frame = sample_frame()
    frame["Class"] = frame["Class"].astype(str)

    result = validate_ulb_dataset(frame)

    assert result.columns.tolist() == ULB_COLUMNS
    assert str(result["Class"].dtype) == "int8"


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("Amount", -1, "Amount values must be non-negative"),
        ("Time", -1, "Time values must be non-negative"),
        ("Class", 2, "Class values must be binary"),
        ("V1", float("inf"), "non-finite numeric values"),
    ],
)
def test_validate_ulb_dataset_rejects_invalid_values(
    column: str, value: float, message: str
) -> None:
    frame = sample_frame()
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        validate_ulb_dataset(frame)


def test_validate_ulb_dataset_reports_invalid_numeric_values() -> None:
    frame = sample_frame()
    frame["V3"] = frame["V3"].astype(object)
    frame.loc[2, "V3"] = "not-a-number"

    with pytest.raises(ValueError, match=r"V3.*2"):
        validate_ulb_dataset(frame)


def test_validate_ulb_dataset_rejects_fractional_time() -> None:
    frame = sample_frame()
    frame["Time"] = frame["Time"].astype(float)
    frame.loc[0, "Time"] = 0.5

    with pytest.raises(ValueError, match="integer seconds"):
        validate_ulb_dataset(frame)


def test_validate_ulb_dataset_rejects_duplicate_dataframe_columns() -> None:
    frame = sample_frame()
    frame.columns = [*frame.columns[:-1], "Amount"]

    with pytest.raises(ValueError, match="duplicate columns"):
        validate_ulb_dataset(frame)


def test_load_ulb_dataset_reads_csv(tmp_path) -> None:
    path = tmp_path / "creditcard.csv"
    sample_frame(3).to_csv(path, index=False)

    result = load_ulb_dataset(path)

    assert len(result) == 3
    assert result["Class"].sum() == 1


def test_load_ulb_dataset_rejects_duplicate_csv_headers(tmp_path) -> None:
    path = tmp_path / "creditcard.csv"
    path.write_text("Time,Time\n0,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate CSV columns"):
        load_ulb_dataset(path)


def test_prepare_ulb_splits_chronologically_and_scales_from_training_only() -> None:
    frame = sample_frame(20).sample(frac=1, random_state=4)

    splits = prepare_ulb_splits(frame)

    assert len(splits.train) == 14
    assert len(splits.validation) == 3
    assert len(splits.test) == 3
    assert splits.train["Time"].min() <= splits.train["Time"].max()
    assert splits.train["Time"].max() < splits.validation["Time"].min()
    assert splits.validation["Time"].max() < splits.test["Time"].min()
    assert splits.scaler["Time"]["mean"] == pytest.approx(6.5)
    assert splits.train["Time"].mean() == pytest.approx(0.0)
    assert splits.validation["Time"].mean() > 0


def test_prepare_ulb_splits_keep_equal_timestamps_together() -> None:
    frame = sample_frame(20)
    frame["Time"] = [timestamp for timestamp in range(10) for _ in range(2)]
    frame = frame.sample(frac=1, random_state=4)

    splits = prepare_ulb_splits(frame)

    train_times = set(splits.train["Time"])
    validation_times = set(splits.validation["Time"])
    test_times = set(splits.test["Time"])
    assert train_times.isdisjoint(validation_times)
    assert train_times.isdisjoint(test_times)
    assert validation_times.isdisjoint(test_times)
    assert len(splits.train) + len(splits.validation) + len(splits.test) == len(frame)


def test_prepare_ulb_splits_rejects_invalid_fractions() -> None:
    with pytest.raises(ValueError, match="must be less than 1"):
        prepare_ulb_splits(sample_frame(), train_fraction=0.8, validation_fraction=0.2)


def test_prepare_ulb_splits_rejects_too_few_timestamps() -> None:
    frame = sample_frame()
    frame["Time"] = 1

    with pytest.raises(ValueError, match="three distinct timestamps"):
        prepare_ulb_splits(frame)


def test_prepare_ulb_cli_writes_splits_and_manifest(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    source = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "processed"
    sample_frame(20).to_csv(source, index=False)

    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "prepare_ulb.py"),
            "--input",
            str(source),
            "--output-dir",
            str(output_dir),
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )

    assert {path.name for path in output_dir.iterdir()} == {
        "train.csv",
        "validation.csv",
        "test.csv",
        "manifest.json",
    }
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 20
    assert manifest["splits"]["train"]["time_min"] == 0
    assert manifest["splits"]["test"]["time_max"] == 19
    assert manifest["split_method"].startswith("chronological")
    assert len(manifest["source"]["sha256"]) == 64
    assert all(len(manifest["splits"][name]["sha256"]) == 64 for name in ("train", "validation", "test"))
