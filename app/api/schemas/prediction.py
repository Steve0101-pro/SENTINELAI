from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


ULB_FEATURE_NAMES = ("Time", *(f"V{index}" for index in range(1, 29)), "Amount")


class PredictionRequest(BaseModel):
    """One ULB credit-card transaction with the model's 30 input fields."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., ge=0)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0)

    @field_validator("Time")
    @classmethod
    def require_integer_seconds(cls, value: float) -> float:
        if not value.is_integer():
            raise ValueError("Time must be a whole number of seconds")
        return value

    @model_validator(mode="before")
    @classmethod
    def accept_nested_features(cls, value: Any) -> Any:
        if isinstance(value, dict) and "features" in value:
            features = value.get("features")
            if not isinstance(features, dict):
                raise ValueError("features must be an object")
            flattened = dict(features)
            # Allow only the transaction object; reject unknown top-level keys.
            flattened.update({key: item for key, item in value.items() if key != "features"})
            return flattened
        return value

    @field_validator("Time", "Amount", *(f"V{index}" for index in range(1, 29)))
    @classmethod
    def require_finite_number(cls, value: float) -> float:
        import math

        if not math.isfinite(value):
            raise ValueError("ULB features must be finite numbers")
        return value

    def feature_values(self) -> list[float]:
        return [getattr(self, name) for name in ULB_FEATURE_NAMES]


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    is_fraud: bool
    threshold: float
