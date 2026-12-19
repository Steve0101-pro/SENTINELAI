from collections import Counter
from typing import Iterable

from pydantic import ValidationError

from synthetic.schemas import Transaction


def validate_transactions(records: Iterable[dict]) -> tuple[list[Transaction], list[dict]]:
    valid: list[Transaction] = []
    errors: list[dict] = []

    for index, record in enumerate(records):
        try:
            valid.append(Transaction.model_validate(record))
        except ValidationError as exc:
            errors.append({"index": index, "errors": exc.errors(include_url=False)})

    return valid, errors


def find_duplicate_transaction_ids(records: Iterable[dict]) -> list[str]:
    counts = Counter(record.get("transaction_id") for record in records)
    return sorted(transaction_id for transaction_id, count in counts.items()
                  if transaction_id is not None and count > 1)
