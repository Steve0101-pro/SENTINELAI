import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from synthetic.customers import Customer
from synthetic.fraud_patterns import FraudPattern
from synthetic.merchants import Merchant
from synthetic.schemas import Transaction, TransactionChannel


class SyntheticGenerator:
    def __init__(
        self,
        seed: int = 42,
        transaction_count: int = 10_000,
        fraud_rate: float = 0.005,
        customer_count: int = 1_000,
        merchant_count: int = 100,
        fraud_patterns: dict[str, bool] | None = None,
        label_delay_hours: int = 24,
    ) -> None:
        self.seed = seed
        self.transaction_count = transaction_count
        self.fraud_rate = fraud_rate
        self.customer_count = customer_count
        self.merchant_count = merchant_count
        self.fraud_patterns = fraud_patterns or {
            "card_testing": True,
            "account_takeover": True,
            "merchant_collusion": True,
        }
        self.label_delay_hours = label_delay_hours
        self.random = random.Random(seed)
        self.numpy_random = np.random.default_rng(seed)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SyntheticGenerator":
        with Path(path).open("r", encoding="utf-8") as handle:
            config: dict[str, Any] = yaml.safe_load(handle)

        simulation = config["simulation"]
        return cls(
            seed=simulation["seed"],
            transaction_count=simulation["transactions"],
            fraud_rate=simulation["fraud_rate"],
            customer_count=config["customers"]["count"],
            merchant_count=config["merchants"]["count"],
            fraud_patterns=config["fraud_patterns"],
        )

    def _customers(self) -> list[Customer]:
        return [
            Customer(
                customer_id=f"cust_{index:05d}",
                account_id=f"acct_{index:05d}",
                age_days=self.random.randint(30, 3650),
            )
            for index in range(self.customer_count)
        ]

    def _merchants(self) -> list[Merchant]:
        categories = ["retail", "travel", "grocery", "digital", "luxury", "fuel", "dining"]
        return [
            Merchant(
                merchant_id=f"merch_{index:04d}",
                category=categories[index % len(categories)],
            )
            for index in range(self.merchant_count)
        ]

    def generate(self) -> list[Transaction]:
        customers = self._customers()
        merchants = self._merchants()
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        previous_by_customer: dict[str, datetime] = {}
        transactions: list[Transaction] = []

        for index in range(self.transaction_count):
            customer = self.random.choice(customers)
            merchant = self.random.choice(merchants)
            timestamp = start + timedelta(seconds=int(index * 30 + self.random.randint(0, 20)))
            previous = previous_by_customer.get(customer.customer_id)

            is_fraud = self.random.random() < self.fraud_rate
            fraud_type: FraudPattern | None = None
            amount = float(max(1.0, self.numpy_random.lognormal(mean=3.8, sigma=0.8)))
            channel = self.random.choice(list(TransactionChannel))
            location = self.random.choice(["London", "Lagos", "New York", "Toronto", "Berlin"])
            device_id = f"device_{self.random.randint(1, max(2, self.customer_count // 3)):05d}"

            if is_fraud:
                enabled_patterns = [name for name, enabled in self.fraud_patterns.items() if enabled]
                selected = enabled_patterns[self.random.randrange(len(enabled_patterns))] if enabled_patterns else "card_testing"

                if selected == "card_testing":
                    fraud_type = FraudPattern.CARD_TESTING
                    amount = float(self.random.uniform(1.0, 20.0))
                    channel = TransactionChannel.ONLINE
                elif selected == "account_takeover":
                    fraud_type = FraudPattern.ACCOUNT_TAKEOVER
                    amount = float(max(250.0, self.numpy_random.normal(900, 250)))
                    location = self.random.choice(["Moscow", "Singapore", "Dubai", "São Paulo"])
                    device_id = f"new_device_{self.random.randint(1_000_000, 9_999_999)}"
                else:
                    fraud_type = FraudPattern.MERCHANT_COLLUSION
                    amount = float(self.random.uniform(80.0, 500.0))

                # Occasional overlap keeps legitimate and fraudulent distributions imperfectly separated.
                if self.random.random() < 0.12:
                    amount = float(max(1.0, self.numpy_random.lognormal(mean=3.8, sigma=0.8)))

            else:
                # Legitimate users occasionally exhibit unusual but plausible behaviour.
                if self.random.random() < 0.015:
                    amount = float(max(250.0, self.numpy_random.normal(900, 250)))

            transaction = Transaction(
                transaction_id=f"txn_{index:09d}",
                customer_id=customer.customer_id,
                account_id=customer.account_id,
                merchant_id=merchant.merchant_id,
                merchant_category=merchant.category,
                transaction_timestamp=timestamp,
                amount=round(amount, 2),
                currency="USD",
                transaction_channel=channel,
                device_id=device_id,
                location=location,
                customer_age_days=customer.age_days,
                previous_transaction_timestamp=previous,
                is_fraud=is_fraud,
                fraud_type=fraud_type.value if fraud_type else None,
                label_timestamp=timestamp + timedelta(hours=self.label_delay_hours) if is_fraud else timestamp,
            )
            transactions.append(transaction)
            previous_by_customer[customer.customer_id] = timestamp

        return transactions
