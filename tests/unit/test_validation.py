from synthetic.schemas import TransactionChannel
from pipelines.validation import find_duplicate_transaction_ids, validate_transactions


def valid_record() -> dict:
    return {
        "transaction_id": "txn_000000001",
        "customer_id": "cust_00001",
        "account_id": "acct_00001",
        "merchant_id": "merch_0001",
        "merchant_category": "retail",
        "transaction_timestamp": "2026-01-01T00:00:00Z",
        "amount": 25.50,
        "currency": "USD",
        "transaction_channel": TransactionChannel.POS,
        "device_id": "device_00001",
        "location": "London",
        "customer_age_days": 365,
        "previous_transaction_timestamp": None,
        "is_fraud": False,
        "fraud_type": None,
        "label_timestamp": "2026-01-01T00:00:00Z",
    }


def test_validate_accepts_valid_transaction() -> None:
    valid, errors = validate_transactions([valid_record()])
    assert len(valid) == 1
    assert errors == []


def test_validate_rejects_invalid_amount() -> None:
    record = valid_record()
    record["amount"] = -1

    valid, errors = validate_transactions([record])
    assert valid == []
    assert errors


def test_find_duplicate_transaction_ids() -> None:
    duplicate = valid_record()
    records = [valid_record(), duplicate]
    assert find_duplicate_transaction_ids(records) == ["txn_000000001"]
