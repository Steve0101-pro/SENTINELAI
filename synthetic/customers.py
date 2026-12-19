from dataclasses import dataclass


@dataclass(frozen=True)
class Customer:
    customer_id: str
    account_id: str
    age_days: int
