from enum import Enum


class FraudPattern(str, Enum):
    CARD_TESTING = "card_testing"
    ACCOUNT_TAKEOVER = "account_takeover"
    MERCHANT_COLLUSION = "merchant_collusion"
