from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterator

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.streaming.kafka import DEFAULT_TOPIC, build_producer, publish_transactions
from synthetic.schemas import Transaction


def read_transactions(path: Path, limit: int | None = None) -> Iterator[Transaction]:
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic transactions CSV does not exist: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if limit is not None:
        frame = frame.head(limit)
    for row in frame.to_dict(orient="records"):
        for field in ("previous_transaction_timestamp", "label_timestamp", "fraud_type"):
            if row.get(field, "") == "":
                row[field] = None
        yield Transaction.model_validate(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay validated synthetic transactions to Kafka")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--bootstrap-servers", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    count = publish_transactions(
        build_producer(args.bootstrap_servers),
        read_transactions(args.input.resolve(), args.limit),
        topic=args.topic,
    )
    print(f"Published {count} transaction events to {args.topic}")


if __name__ == "__main__":
    main()
