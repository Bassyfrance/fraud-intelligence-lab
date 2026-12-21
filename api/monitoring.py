"""Process-local aggregate counters; never retain individual transactions."""

from threading import Lock
from time import perf_counter

from starlette.responses import JSONResponse

from api.schemas import MAX_BODY_BYTES

PREDICTION_PATHS = frozenset({"/v1/predict", "/v1/predict-batch"})


class Metrics:
    def __init__(self):
        self._lock = Lock()
        self._requests = self._errors = self._rows = self._alerts = 0
        self._elapsed = 0.0

    def record(self, status, elapsed, rows, alerts):
        with self._lock:
            self._requests += 1
            self._errors += int(status >= 400)
            self._elapsed += elapsed
            if status < 400:
                self._rows += rows
                self._alerts += alerts

    def snapshot(self):
        with self._lock:
            return {
                "prediction_requests": self._requests,
                "prediction_errors": self._errors,
                "mean_response_ms": (
                    1000 * self._elapsed / self._requests if self._requests else None
                ),
                "scored_transactions": self._rows,
                "alerts": self._alerts,
                "observed_alert_rate": self._alerts / self._rows if self._rows else None,
                "scope": "Process-local submitted inputs; not fraud prevalence or drift evidence.",
            }


class PredictionMiddleware:
    """Enforce a streaming body cap, record counts, and suppress payload logging."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in PREDICTION_PATHS
        ):
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        status = 500
        state = scope.setdefault("state", {})
        state.update(scored_rows=0, alert_count=0)
        metrics = scope["app"].state.metrics
        body = bytearray()

        async def capture(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    status = 499
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    await JSONResponse(
                        {"detail": "Request body exceeds 128 KiB."}, status_code=413
                    )(scope, receive, capture)
                    return
                body.extend(chunk)
                if not message.get("more_body", False):
                    break

            forwarded = False

            async def replay():
                nonlocal forwarded
                if not forwarded:
                    forwarded = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, capture)
        finally:
            metrics.record(
                status, perf_counter() - start, state["scored_rows"], state["alert_count"]
            )
