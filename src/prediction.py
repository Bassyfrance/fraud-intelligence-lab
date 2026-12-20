
"""Verified inference for the frozen PaySim v1 classifier.

This module is a synthetic-data demonstration.
Scores are not calibrated fraud probabilities.
No model training is performed.
"""

from pathlib import Path
from numbers import Real
from importlib.metadata import version

import hashlib
import json

import numpy as np
import pandas as pd

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

APPROVED_FEATURES = ("type", "amount")

APPROVED_TYPES = ("CASH_OUT", "TRANSFER")

FROZEN_THRESHOLD = 0.9889674782752991

EXPECTED_XGBOOST_VERSION = "3.4.1"

EXPECTED_MODEL_SHA256 = (
    "27bfd8d7b71c54e1bfcc6d5947d010c74"
    "de9bb2e2f46ee64bdb45f56ab6d4b96"
)

EXPECTED_TRANSFORMED_FEATURES = [

    "type__type_CASH_OUT",

    "type__type_TRANSFER",

    "amount__amount"

]


def sha256_file(path):
    """Calculate a file fingerprint."""

    with Path(path).open("rb") as file:

        return hashlib.sha256(
            file.read()
        ).hexdigest()


def validate_transactions(frame):
    """Validate the approved two-feature input schema."""

    if not isinstance(frame, pd.DataFrame):

        raise TypeError(
            "Expected a pandas DataFrame."
        )

    if tuple(frame.columns) != APPROVED_FEATURES:

        raise ValueError(
            "Input must contain only type and amount, "
            "in that order."
        )

    if frame.empty:

        raise ValueError(
            "At least one transaction is required."
        )

    if not frame["type"].isin(APPROVED_TYPES).all():

        raise ValueError(
            "Only CASH_OUT and TRANSFER are supported."
        )

    amounts = []

    for value in frame["amount"]:

        if isinstance(value, (bool, np.bool_)):

            raise ValueError(
                "Boolean amounts are invalid."
            )

        if not isinstance(value, Real):

            raise ValueError(
                "Amount must be a real numeric value."
            )

        try:

            number = float(value)

        except (ValueError, TypeError, OverflowError) as error:

            raise ValueError(
                "Invalid amount."
            ) from error

        if not np.isfinite(number):

            raise ValueError(
                "Amount must be finite."
            )

        if number < 0:

            raise ValueError(
                "Amount must be non-negative."
            )

        if number > np.finfo(np.float32).max:

            raise ValueError(
                "Amount exceeds model numeric range."
            )

        amounts.append(number)

    validated = frame.copy()

    validated["type"] = validated["type"].astype(
        "string"
    )

    validated["amount"] = np.asarray(
        amounts,
        dtype=np.float64
    )

    return validated


def preprocess(frame):
    """Reconstruct verified original feature order."""

    validated = validate_transactions(frame)

    transaction_types = validated["type"].to_numpy()

    amount = validated["amount"].to_numpy(
        dtype=np.float64
    )

    return np.column_stack([

        (transaction_types == "CASH_OUT").astype(
            np.float64
        ),

        (transaction_types == "TRANSFER").astype(
            np.float64
        ),

        amount

    ])


def apply_threshold(scores):
    """Apply the approved frozen operating threshold."""

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite model score."
        )

    if ((scores < 0) | (scores > 1)).any():

        raise ValueError(
            "Model score outside valid range."
        )

    return scores >= FROZEN_THRESHOLD


class FrozenFraudModel:
    """Load and apply the verified native v1 classifier."""

    def __init__(self, model_directory=None):

        if model_directory is None:

            model_directory = (
                PROJECT_ROOT / "models"
            )

        self.model_directory = Path(
            model_directory
        )

        self.model_path = (

            self.model_directory

            / "xgboost_v1.json"

        )

        metadata_path = (

            self.model_directory

            / "model_metadata.json"

        )

        if version("xgboost") != EXPECTED_XGBOOST_VERSION:

            raise RuntimeError(
                "Unexpected XGBoost version. "
                "Use the verified dependency version."
            )

        with metadata_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        contracts = {

            "model_name": "B4_xgboost",

            "native_model_file": "xgboost_v1.json",

            "native_model_sha256":
                EXPECTED_MODEL_SHA256,

            "approved_features":
                list(APPROVED_FEATURES),

            "category_order":
                list(APPROVED_TYPES),

            "transformed_features":
                EXPECTED_TRANSFORMED_FEATURES,

            "class_order":
                [0, 1],

            "frozen_threshold":
                FROZEN_THRESHOLD,

            "model_retrained":
                False,

            "holdout_rescored":
                False
        }

        for key, expected in contracts.items():

            if self.metadata.get(key) != expected:

                raise RuntimeError(
                    f"Model metadata mismatch: {key}"
                )

        if sha256_file(self.model_path) != EXPECTED_MODEL_SHA256:

            raise RuntimeError(
                "Native model SHA-256 verification failed."
            )

        self.classifier = XGBClassifier()

        self.classifier.load_model(
            str(self.model_path)
        )

        if list(self.classifier.classes_) != [0, 1]:

            raise RuntimeError(
                "Unexpected fitted class order."
            )

        if self.classifier.get_booster().num_features() != 3:

            raise RuntimeError(
                "Unexpected model feature count."
            )

    def predict(self, frame):
        """Return a model score and alert for each input."""

        validated = validate_transactions(frame)

        matrix = preprocess(validated)

        scores = self.classifier.predict_proba(

            matrix

        )[:, 1].astype(np.float64)

        result = validated.copy()

        result["model_score"] = scores

        result["alert"] = apply_threshold(scores)

        return result

    def predict_one(self, transaction_type, amount):
        """Assess one artificial transaction example."""

        frame = pd.DataFrame([{

            "type": transaction_type,

            "amount": amount

        }])

        result = self.predict(frame).iloc[0]

        return {

            "type": str(result["type"]),

            "amount": float(result["amount"]),

            "model_score": float(result["model_score"]),

            "alert": bool(result["alert"]),

            "threshold": FROZEN_THRESHOLD,

            "score_interpretation":
                "Uncalibrated model score"
        }
