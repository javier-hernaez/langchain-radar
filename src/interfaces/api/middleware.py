import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from src.infrastructure.telemetry.metrics import get_metrics

# Lo que manda el cliente vuelve en la respuesta y acaba en los registros
_CORRELATION_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})


def _route_template(request: Request) -> str:
    """Etiqueta de ruta de baja cardinalidad (plantilla, no la URL concreta)."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    return route_path if isinstance(route_path, str) else "unmatched"


class CorrelationAndTelemetryMiddleware(BaseHTTPMiddleware):
    """Middleware que asigna un Correlation-ID a cada petición y mide latencias para Prometheus."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        received_id = request.headers.get("X-Correlation-ID", "")
        correlation_id = (
            received_id if _CORRELATION_ID.fullmatch(received_id) else str(uuid.uuid4())
        )
        request.state.correlation_id = correlation_id

        metrics = get_metrics()
        # Un cliente puede inventarse métodos, y cada uno ocuparía memoria para siempre
        method = request.method if request.method in _METHODS else "OTHER"
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            status_code = str(response.status_code)
        except Exception:
            path = _route_template(request)
            metrics.inc_counter(
                "http_requests_total",
                labels={"method": method, "path": path, "status": "500"},
            )
            raise

        elapsed = time.perf_counter() - start_time
        path = _route_template(request)
        response.headers["X-Correlation-ID"] = correlation_id
        response.headers["X-Response-Time-Seconds"] = f"{elapsed:.4f}"

        metrics.inc_counter(
            "http_requests_total",
            labels={"method": method, "path": path, "status": status_code},
        )
        metrics.observe_histogram(
            "http_request_duration_seconds",
            elapsed,
            labels={"method": method, "path": path},
        )

        return response
