from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.session import get_session_factory, init_db
from pipelines.streaming.consumer import run_consumer
from pipelines.streaming.kafka import DEFAULT_TOPIC


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume and idempotently persist Kafka transaction events")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--bootstrap-servers")
    parser.add_argument("--group-id", default="sentinelai-transaction-ingestion-v1")
    parser.add_argument("--max-messages", type=int)
    args = parser.parse_args()
    if args.max_messages is not None and args.max_messages < 1:
        parser.error("--max-messages must be positive")
    init_db()
    count = run_consumer(
        get_session_factory(),
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        group_id=args.group_id,
        max_messages=args.max_messages,
    )
    print(f"Consumed {count} Kafka messages")


if __name__ == "__main__":
    main()
