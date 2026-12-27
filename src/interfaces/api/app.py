from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import PlainTextResponse

from config.settings import Settings, get_settings
from src.infrastructure.telemetry.metrics import get_metrics
from src.interfaces.api.docs import router as docs_router
from src.interfaces.api.middleware import CorrelationAndTelemetryMiddleware
from src.interfaces.api.security import SecurityHeadersMiddleware
from src.interfaces.api.v1.catalog import router as catalog_router
from src.interfaces.api.v1.health import router as health_router
from src.interfaces.api.v1.search import router as search_router
from src.interfaces.api.v1.webhook import router as webhook_router

# Las peticiones son una consulta corta en JSON. Los avisos de GitHub tienen su propio límite
_MAX_BODY_BYTES = 64 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    """Crea y configura la aplicación FastAPI para LangChain Radar."""
    settings = settings or get_settings()
    app = FastAPI(
        title="LangChain Radar API",
        description="Pipeline RAG de Ingesta Continua y Búsqueda Semántica Híbrida",
        version="0.1.0",
        # Las páginas que trae FastAPI cargan la última versión de sus scripts sin comprobarla
        docs_url=None,
        redoc_url=None,
        max_body_size=_MAX_BODY_BYTES,
    )

    app.add_middleware(CorrelationAndTelemetryMiddleware)
    if settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Correlation-ID"],
            expose_headers=["X-Correlation-ID"],
        )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts, www_redirect=False
    )
    app.add_middleware(SecurityHeadersMiddleware)

    # Registrar routers
    app.include_router(docs_router)
    app.include_router(webhook_router)
    app.include_router(search_router)
    app.include_router(catalog_router)
    app.include_router(health_router)

    @app.get(
        "/metrics",
        response_class=PlainTextResponse,
        include_in_schema=True,
        tags=["Observability"],
        summary="Métricas globales Prometheus",
    )
    async def root_metrics() -> PlainTextResponse:
        metrics = get_metrics()
        return PlainTextResponse(
            content=metrics.generate_prometheus_text(),
            media_type="text/plain; version=0.0.4",
        )

    return app


app = create_app()
