"""Serve the verified classifier without training or changing its threshold."""

from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.monitoring import Metrics, PredictionMiddleware
from api.schemas import (
    DISCLAIMER,
    MAX_BATCH_SIZE,
    BatchRequest,
    BatchResponse,
    SingleResponse,
    Transaction,
)
from src.prediction import (
    APPROVED_TYPES,
    EXPECTED_MODEL_SHA256,
    EXPECTED_XGBOOST_VERSION,
    FROZEN_THRESHOLD,
    FrozenFraudModel,
)


def create_app(model_directory: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        # The existing loader checks dependency version, metadata, SHA-256 and class order.
        # Failure prevents successful ASGI startup; no unverified model is served.
        application.state.model = FrozenFraudModel(model_directory)
        application.state.metrics = Metrics()
        try:
            yield
        finally:
            application.state.model = None

    application = FastAPI(
        title="Fraud Intelligence Lab API",
        version="1.0.0",
        description=DISCLAIMER,
        lifespan=lifespan,
    )
    application.add_middleware(PredictionMiddleware)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        # Default validation errors can include the raw input and arbitrary field names.
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    "Invalid request. Use only type (CASH_OUT or TRANSFER) and "
                    "a finite, non-negative numeric amount within the model range. "
                    "Batch requests require 1–1000 transactions. Extra fields are forbidden."
                )
            },
        )

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.get("/ready")
    def ready(request: Request):
        if getattr(request.app.state, "model", None) is None:
            raise HTTPException(503, "Model unavailable.")
        return {"status": "ready", "model_verified_at_startup": True}

    @application.get("/v1/model-info")
    def model_info(request: Request):
        ready(request)
        return {
            "api_version": "1.0.0",
            "model_version": "v1",
            "model_name": "B4_xgboost",
            "model_sha256": EXPECTED_MODEL_SHA256,
            "xgboost_version": EXPECTED_XGBOOST_VERSION,
            "threshold": FROZEN_THRESHOLD,
            "input_types": list(APPROVED_TYPES),
            "max_batch_size": MAX_BATCH_SIZE,
            "score_calibrated": False,
            "limitations": [
                "Synthetic PaySim data; no real-world banking validation.",
                "Only transaction type and amount are used.",
                "Primary-test recall 17.5%; no TRANSFER fraud detected in validation.",
            ],
            "disclaimer": DISCLAIMER,
        }

    def score(request: Request, transactions: list[Transaction]):
        ready(request)
        try:
            frame = pd.DataFrame(
                [item.model_dump() for item in transactions], columns=["type", "amount"]
            )
            result = request.app.state.model.predict(frame)
            predictions = [
                {"score": float(value), "alert": bool(alert)}
                for value, alert in zip(result["model_score"], result["alert"], strict=True)
            ]
        except Exception:  # noqa: BLE001 - redact all inference failures
            # Never expose input values or internal exception text to clients or logs.
            raise HTTPException(500, "Model inference failed.") from None
        request.state.scored_rows = len(predictions)
        request.state.alert_count = sum(item["alert"] for item in predictions)
        return predictions

    @application.post("/v1/predict", response_model=SingleResponse)
    def predict(transaction: Transaction, request: Request):
        return {
            **score(request, [transaction])[0],
            "threshold": FROZEN_THRESHOLD,
        }

    @application.post("/v1/predict-batch", response_model=BatchResponse)
    def predict_batch(batch: BatchRequest, request: Request):
        return {
            "predictions": score(request, batch.transactions),
            "threshold": FROZEN_THRESHOLD,
        }

    @application.get("/metrics")
    def metrics(request: Request):
        ready(request)
        return request.app.state.metrics.snapshot()

    return application


app = create_app()
