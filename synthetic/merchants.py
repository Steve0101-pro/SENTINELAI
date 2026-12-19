from dataclasses import dataclass


@dataclass(frozen=True)
class Merchant:
    merchant_id: str
    category: str
