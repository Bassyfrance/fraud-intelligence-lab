"""Artificial-input assessment using the existing, verified inference contract."""
import csv
import io
import math
import numpy as np
import pandas as pd

MAX_ROWS = 2000
MAX_BYTES = 256 * 1024
MAX_AMOUNT = 100_000_000.0
TYPES = ("CASH_OUT", "TRANSFER")

def read_csv_bytes(payload):
    """Reject private/extra columns, oversize, malformed and nonnumeric input."""
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_BYTES:
        raise ValueError("Use a non-empty CSV no larger than 256 KiB.")
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, None) != ["type", "amount"]:
            raise ValueError("Header must be exactly type,amount in that order.")
        rows = []
        for row in reader:
            if not row:  # blank lines
                continue
            if len(row) != 2:
                raise ValueError("Each row must contain exactly two fields.")
            kind, value = row
            if kind not in TYPES:
                raise ValueError("Use CASH_OUT or TRANSFER only.")
            try:
                amount = float(value)
            except ValueError:
                raise ValueError("Amounts must be numeric.") from None
            if not math.isfinite(amount) or not 0 <= amount <= MAX_AMOUNT:
                raise ValueError("Amounts must be finite and between 0 and 100 million.")
            rows.append((kind, amount))
            if len(rows) > MAX_ROWS:
                raise ValueError("Use at most 2,000 artificial transactions.")
    except (UnicodeError, csv.Error):
        raise ValueError("Use a valid UTF-8 CSV.") from None
    if not rows:
        raise ValueError("At least one artificial transaction is needed.")
    from src.prediction import validate_transactions
    return validate_transactions(pd.DataFrame(rows, columns=["type", "amount"]))

def explain(model, kind, amount):
    from src.prediction import preprocess
    from xgboost import DMatrix
    frame = pd.DataFrame({"type": [kind], "amount": [amount]})
    result = model.predict_one(kind, amount)
    matrix = preprocess(frame)
    booster = model.classifier.get_booster()
    dm = DMatrix(matrix, feature_names=booster.feature_names)
    contributions = np.asarray(booster.predict(dm, pred_contribs=True, approx_contribs=False), dtype=float)
    margin = float(booster.predict(dm, output_margin=True).reshape(-1)[0])
    if contributions.shape != (1, 4) or not np.isfinite(contributions).all():
        raise RuntimeError("Unexpected TreeSHAP output.")
    cash, transfer, amount_shap, base = map(float, contributions[0])
    type_shap = cash + transfer
    if not np.isclose(base + type_shap + amount_shap, margin, atol=2e-4, rtol=1e-5):
        raise RuntimeError("TreeSHAP margin additivity check failed.")
    score = 1 / (1 + math.exp(-margin)) if margin >= 0 else math.exp(margin) / (1 + math.exp(margin))
    if not np.isclose(score, result["model_score"], atol=2e-6, rtol=0):
        raise RuntimeError("SHAP margin does not reproduce the model score.")
    return {**result, "base": base, "type_shap": type_shap, "amount_shap": amount_shap,
            "margin": margin}

def artificial_grid(model):
    # Fixed, log-spaced illustrative inputs; NOT a validation/traffic sample.
    amounts = np.unique(np.r_[0., np.geomspace(1, MAX_AMOUNT, 360),
                             100, 1000, 10000, 100000, 1e6, 1e7])
    frame = pd.DataFrame([(k, a) for k in TYPES for a in amounts], columns=["type", "amount"])
    return model.predict(frame)

def scenario_counts(scores, threshold):
    """Count alerts on explicitly artificial examples, not an operational rate."""
    scores = np.asarray(scores, dtype=float)
    if not 0 <= threshold <= 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid what-if scores or threshold.")
    return int((scores >= threshold).sum()), len(scores)
