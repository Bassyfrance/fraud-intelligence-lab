"""Strict, bounded public API contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_SIZE = 1000
MAX_BODY_BYTES = 128 * 1024
MAX_AMOUNT = 3.4028234663852886e38
DISCLAIMER = (
    "Uncalibrated model score; synthetic PaySim research demonstration only. "
    "An alert is not proof of fraud, and no alert is not proof of legitimacy."
)


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["CASH_OUT", "TRANSFER"]
    amount: Annotated[float, Field(strict=True, ge=0, le=MAX_AMOUNT, allow_inf_nan=False)]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    transactions: Annotated[list[Transaction], Field(min_length=1, max_length=MAX_BATCH_SIZE)]


class Prediction(BaseModel):
    score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    alert: bool


class SingleResponse(Prediction):
    threshold: float = Field(examples=[0.9889674782752991])
    model_version: Literal["v1"] = "v1"
    disclaimer: str = DISCLAIMER


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    threshold: float = Field(examples=[0.9889674782752991])
    model_version: Literal["v1"] = "v1"
    disclaimer: str = DISCLAIMER
