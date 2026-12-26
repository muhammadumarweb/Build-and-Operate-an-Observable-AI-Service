"""Support Ticket Intent Service: FastAPI app with health, version, predict and metrics.

Run:  uvicorn app.main:app --port 8000
Pick a model version explicitly with MODEL_VERSION=1.1.0 (default: registry production).
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.observability import Chaos, RequestLogger, RollingMetrics
from app.registry import LoadedModel, load_model, resolve_version
from app.schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from app.settings import APP_VERSION, LOW_CONFIDENCE_THRESHOLD, request_log_path

log = logging.getLogger("intent-service")


def _error(status: int, error: str, message: str, request: Request, details: list | None = None) -> JSONResponse:
    body = ErrorResponse(error=error, message=message, request_id=request.state.request_id, details=details)
    return JSONResponse(status_code=status, content=body.model_dump(exclude_none=True))


def create_app(model_version: str | None = None, log_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.model_error = None
        try:
            app.state.model = load_model(resolve_version(model_version))
            log.info("loaded model %s", app.state.model.version)
        except Exception as exc:  # service still starts; /health reports 503
            app.state.model_error = str(exc)
            log.error("model failed to load: %s", exc)
        yield

    app = FastAPI(
        title="Support Ticket Intent Service",
        version=APP_VERSION,
        description="Classifies customer support messages into intents. Observable: request IDs, versions, latency, drift.",
        lifespan=lifespan,
    )
    app.state.logger = RequestLogger(log_path or request_log_path())
    app.state.metrics = RollingMetrics()
    app.state.chaos = Chaos(
        latency_ms=float(os.environ.get("CHAOS_LATENCY_MS", 0)),
        error_rate=float(os.environ.get("CHAOS_ERROR_RATE", 0)),
    )

    # ------------------------------------------------------------- middleware
    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.extra = {}
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # last line of defence: never leak a stack trace
            log.exception("unhandled error")
            response = _error(500, "internal_error", f"Unexpected error: {type(exc).__name__}", request)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        model: LoadedModel | None = getattr(request.app.state, "model", None)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Model-Version"] = model.version if model else "none"
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request.state.request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": latency_ms,
            "app_version": APP_VERSION,
            "model_version": model.version if model else None,
            **request.state.extra,
        }
        request.app.state.logger.write(record)
        request.app.state.metrics.add(response.status_code, latency_ms)
        return response

    # ------------------------------------------------------------- error handlers
    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]
        request.state.extra["error"] = "validation_error"
        return _error(422, "validation_error", "Request body is invalid", request, details)

    # ------------------------------------------------------------- routes
    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health(request: Request):
        model = request.app.state.model
        body = HealthResponse(
            status="ok" if model else "unavailable",
            model_loaded=model is not None,
            model_version=model.version if model else None,
            app_version=APP_VERSION,
        )
        return JSONResponse(status_code=200 if model else 503, content=body.model_dump())

    @app.get("/version")
    def version(request: Request):
        model = request.app.state.model
        meta = model.metadata if model else {}
        return {
            "app_version": APP_VERSION,
            "model_version": model.version if model else None,
            "model_type": meta.get("model_type"),
            "trained_at": meta.get("trained_at"),
            "git_sha": meta.get("git_sha"),
            "data_sha256": meta.get("data_sha256"),
        }

    @app.post("/predict", response_model=PredictResponse, responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def predict(payload: PredictRequest, request: Request):
        start = time.perf_counter()
        model: LoadedModel | None = request.app.state.model
        if model is None:
            return _error(503, "model_unavailable", "No model is loaded", request)
        chaos: Chaos = request.app.state.chaos
        try:
            if chaos.active:
                time.sleep(chaos.extra_delay_s())
                if chaos.should_fail():
                    raise RuntimeError("injected fault (chaos mode)")
            pred = model.predict(payload.text)
        except Exception as exc:
            request.state.extra["error"] = str(exc)
            return _error(500, "internal_error", "Prediction failed", request)

        low = pred.confidence < LOW_CONFIDENCE_THRESHOLD
        # Log input *statistics*, never raw customer text.
        request.state.extra.update(
            label=pred.label,
            confidence=pred.confidence,
            low_confidence=low,
            n_tokens=pred.n_tokens,
            n_chars=len(payload.text),
            oov_rate=pred.oov_rate,
        )
        return PredictResponse(
            request_id=request.state.request_id,
            label=pred.label,
            confidence=pred.confidence,
            low_confidence=low,
            probabilities=pred.probabilities,
            model_version=model.version,
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
        )

    @app.get("/metrics")
    def metrics(request: Request):
        return {"model_version": getattr(request.app.state.model, "version", None), **request.app.state.metrics.snapshot()}

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
app = create_app()
