import asyncio
import hmac
import logging
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from config.settings import Settings, get_settings
from src.application.use_cases.reindex import ReindexUseCase
from src.domain.exceptions import DomainError
from src.domain.ports.state_store import StateStore
from src.domain.ports.vector_store import VectorRepository
from src.infrastructure.state.redis_state import RedisStateStore
from src.infrastructure.vector.qdrant_adapter import QdrantVectorAdapter
from src.interfaces.api.v1.search import get_embedding_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Ops & Governance"])

# Lo que se espera a cada servicio antes de darlo por caído
_PROBE_SECONDS = 2.0

_vector_repo: VectorRepository | None = None
_state_store: StateStore | None = None
_reindex_use_case: ReindexUseCase | None = None


def get_vector_repo() -> VectorRepository:
    global _vector_repo
    if _vector_repo is None:
        _vector_repo = QdrantVectorAdapter()
    return _vector_repo


def set_health_vector_repo(repo: VectorRepository | None) -> None:
    global _vector_repo
    _vector_repo = repo


def get_state_store() -> StateStore:
    global _state_store
    if _state_store is None:
        _state_store = RedisStateStore.from_settings(get_settings())
    return _state_store


def set_health_state_store(store: StateStore | None) -> None:
    global _state_store
    _state_store = store


def get_reindex_use_case() -> ReindexUseCase:
    if _reindex_use_case is not None:
        return _reindex_use_case
    embedder = get_embedding_engine()
    # La colección nueva se crea con la dimensión del modelo configurado, no con la de la anterior
    return ReindexUseCase(QdrantVectorAdapter(dimension=embedder.dimension), embedder)


def set_reindex_use_case(use_case: ReindexUseCase | None) -> None:
    global _reindex_use_case
    _reindex_use_case = use_case


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    components: dict[str, str]


class ReindexStatus(BaseModel):
    status: Literal["running", "completed", "failed"]
    collection: str
    started_at: datetime
    finished_at: datetime | None = None
    previous_collection: str | None = None
    chunks_copied: int = 0
    error: str | None = None


class SyncStatusResponse(BaseModel):
    active_collection: str
    resolved_collection: str | None = Field(
        default=None, description="Colección real que hay detrás del alias"
    )
    stream_key: str
    environment: str
    timestamp: datetime
    last_commit_sha: str | None = None
    last_synced_at: datetime | None = None
    total_processed_prs: int = 0
    reindex: ReindexStatus | None = Field(
        default=None, description="Última reindexación lanzada desde esta API"
    )


class ReindexRequest(BaseModel):
    new_version_tag: str = Field(
        pattern=r"^[A-Za-z0-9_-]{1,40}$",
        description="Tag identificador de la nueva versión o modelo de embedding",
    )


# Estado y tarea de la reindexación en curso. La tarea se guarda para que no la recoja el recolector
_reindex_status: ReindexStatus | None = None
_reindex_task: asyncio.Task[None] | None = None


async def _run_reindex(use_case: ReindexUseCase, alias: str, status_: ReindexStatus) -> None:
    """Reindexa en segundo plano y deja el resultado a la vista en /status/sync."""
    global _reindex_status
    try:
        summary = await use_case.execute(active=alias, new_collection=status_.collection)
    except Exception as e:
        logger.exception("La reindexación hacia '%s' ha fallado", status_.collection)
        _reindex_status = status_.model_copy(
            update={
                "status": "failed",
                "finished_at": datetime.now(UTC),
                "error": e.message if isinstance(e, DomainError) else type(e).__name__,
            }
        )
        return
    logger.info(
        "Alias '%s' apunta ahora a '%s' (%d fragmentos)",
        alias,
        summary.new_collection,
        summary.chunks_copied,
    )
    _reindex_status = status_.model_copy(
        update={
            "status": "completed",
            "finished_at": datetime.now(UTC),
            "previous_collection": summary.previous_collection,
            "chunks_copied": summary.chunks_copied,
        }
    )


def verify_admin_token(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Valida el token Bearer para endpoints de gobernanza administrativa."""
    if not settings.secret_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="La administración está apagada: falta definir SECRET_KEY",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Cabecera Authorization Bearer requerida",
        )
    token = authorization.removeprefix("Bearer ").strip()
    # Comparación en tiempo constante para evitar ataques de temporización
    if not hmac.compare_digest(token.encode("utf-8"), settings.secret_key.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token administrativo inválido",
        )


async def _probe(name: str, call: Awaitable[object]) -> str:
    """Resultado de una consulta mínima a un servicio."""
    try:
        await asyncio.wait_for(call, _PROBE_SECONDS)
    except (DomainError, TimeoutError) as e:
        logger.warning("%s no contesta: %s", name, e or type(e).__name__)
        return "unavailable"
    return "healthy"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Estado de la API y de los servicios que necesita",
    description=(
        "Responde 200 siempre que la API esté en marcha. `status` vale `degraded` si no contesta Qdrant o "
        "Redis, y `components` dice cuál."
    ),
)
async def check_health(
    settings: Annotated[Settings, Depends(get_settings)],
    state_store: Annotated[StateStore, Depends(get_state_store)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
) -> HealthResponse:
    """Pregunta a Qdrant y a Redis, sin esperar mucho por ninguno."""
    qdrant, redis = await asyncio.gather(
        _probe("qdrant", vector_repo.resolve_collection(settings.qdrant_collection_active)),
        _probe("redis", state_store.get_processed_pr_count()),
    )
    components = {"api": "healthy", "qdrant": qdrant, "redis": redis}
    healthy = all(state == "healthy" for state in components.values())
    return HealthResponse(
        status="healthy" if healthy else "degraded",
        timestamp=datetime.now(UTC),
        components=components,
    )


@router.get(
    "/status/sync",
    response_model=SyncStatusResponse,
    summary="Estado de sincronización y colecciones activas",
)
async def get_sync_status(
    settings: Annotated[Settings, Depends(get_settings)],
    state_store: Annotated[StateStore, Depends(get_state_store)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
) -> SyncStatusResponse:
    """Consulta la colección activa y el estado del stream de ingesta."""
    last_commit_sha: str | None = None
    last_synced_at: datetime | None = None
    total_prs = 0

    try:
        # Avanzan por separado la carga del histórico y los avisos de GitHub: cuenta lo último de los dos
        checkpoints = [
            cp
            for name in ("backfill_cursor", "stream_consumer")
            if (cp := await state_store.get_checkpoint(name))
        ]
        if checkpoints:
            cp = max(checkpoints, key=lambda c: c.last_synced_at)
            last_commit_sha = cp.last_commit_sha
            last_synced_at = cp.last_synced_at
        total_prs = await state_store.get_processed_pr_count()
    except Exception as e:
        logger.warning("No se pudo obtener información detallada del state_store: %s", e)

    resolved: str | None = None
    try:
        resolved = await vector_repo.resolve_collection(settings.qdrant_collection_active)
    except DomainError as e:
        logger.warning("No se pudo consultar la colección activa: %s", e)

    return SyncStatusResponse(
        active_collection=settings.qdrant_collection_active,
        resolved_collection=resolved,
        stream_key=settings.redis_stream_key,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
        last_commit_sha=last_commit_sha,
        last_synced_at=last_synced_at,
        total_processed_prs=total_prs,
        reindex=_reindex_status,
    )


@router.post(
    "/admin/reindex",
    response_model=ReindexStatus,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Reindexar en una colección nueva sin cortar las búsquedas",
    description=(
        "Vuelve a calcular los vectores de todo el índice en segundo plano y cambia el alias al acabar. "
        "El avance se consulta en `/api/v1/status/sync`."
    ),
    dependencies=[Depends(verify_admin_token)],
)
async def trigger_reindex(
    request: ReindexRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    use_case: Annotated[ReindexUseCase, Depends(get_reindex_use_case)],
) -> ReindexStatus:
    """Lanza la reindexación si no hay otra en marcha."""
    global _reindex_status, _reindex_task
    if _reindex_task is not None and not _reindex_task.done():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Ya hay una reindexación en marcha"
        )
    _reindex_status = ReindexStatus(
        status="running",
        collection=f"{settings.qdrant_collection_prefix}_{request.new_version_tag}",
        started_at=datetime.now(UTC),
    )
    _reindex_task = asyncio.create_task(
        _run_reindex(use_case, settings.qdrant_collection_active, _reindex_status)
    )
    return _reindex_status


@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Métricas operativas de Prometheus",
    description="Expone contadores y tiempos del pipeline para Prometheus.",
)
async def get_prometheus_metrics() -> PlainTextResponse:
    """Expone métricas en formato estándar de Prometheus."""
    from src.infrastructure.telemetry.metrics import get_metrics

    metrics = get_metrics()
    content = metrics.generate_prometheus_text()
    return PlainTextResponse(content=content, media_type="text/plain; version=0.0.4")
