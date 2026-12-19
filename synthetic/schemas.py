from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class TransactionChannel(str, Enum):
    ONLINE = "online"
    POS = "pos"
    MOBILE = "mobile"


class Transaction(BaseModel):
    transaction_id: str
    customer_id: str
    account_id: str
    merchant_id: str
    merchant_category: str
    transaction_timestamp: datetime
    amount: float = Field(gt=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    transaction_channel: TransactionChannel
    device_id: str
    location: str
    customer_age_days: int = Field(ge=0)
    previous_transaction_timestamp: datetime | None = None
    is_fraud: bool
    fraud_type: str | None = None
    label_timestamp: datetime | None = None
