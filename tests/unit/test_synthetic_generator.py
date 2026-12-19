from synthetic.generator import SyntheticGenerator


def test_generator_is_reproducible() -> None:
    first = SyntheticGenerator(seed=42, transaction_count=200, fraud_rate=0.1).generate()
    second = SyntheticGenerator(seed=42, transaction_count=200, fraud_rate=0.1).generate()

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]


def test_generator_is_chronological() -> None:
    transactions = SyntheticGenerator(seed=7, transaction_count=300, fraud_rate=0.05).generate()

    timestamps = [item.transaction_timestamp for item in transactions]
    assert timestamps == sorted(timestamps)


def test_generator_supports_configurable_fraud_patterns() -> None:
    transactions = SyntheticGenerator(
        seed=11,
        transaction_count=500,
        fraud_rate=0.5,
        fraud_patterns={"card_testing": True, "account_takeover": False, "merchant_collusion": False},
    ).generate()

    assert all(item.fraud_type != "account_takeover" for item in transactions if item.is_fraud)
