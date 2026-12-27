from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from config.settings import Settings, get_settings
from src.domain.models.catalog import ChangesResponse, SymbolResponse
from src.domain.ports.vector_store import VectorRepository
from src.interfaces.api.v1.health import get_vector_repo

router = APIRouter(prefix="/api/v1", tags=["Catalog"])


@router.get(
    "/symbols/{name}",
    response_model=SymbolResponse,
    summary="Definición de una clase, método o función por su nombre",
    description="Busca por nombre exacto, sin similitud: `BaseChatModel`, `BaseChatModel.bind_tools` o `bind_tools`.",
)
async def get_symbol(
    name: Annotated[str, Path(min_length=2, max_length=200)],
    settings: Annotated[Settings, Depends(get_settings)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> SymbolResponse:
    """Devuelve las definiciones que coinciden, o ninguna si el nombre no está indexado."""
    matches = await vector_repo.find_symbol(settings.qdrant_collection_active, name, limit)
    return SymbolResponse(name=name, matches=tuple(matches))


@router.get(
    "/changes",
    response_model=ChangesResponse,
    summary="PR fusionados en los últimos días",
    description="Resume los PR a partir de sus diffs indexados, del más reciente al más antiguo.",
)
async def get_changes(
    settings: Annotated[Settings, Depends(get_settings)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
    days: Annotated[int, Query(ge=1, le=365)] = 14,
    since: Annotated[datetime | None, Query(description="Si se da, sustituye a `days`")] = None,
    module: Annotated[
        str | None, Query(max_length=200, description="Por ejemplo, `langchain_core.tools`")
    ] = None,
    breaking_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ChangesResponse:
    """Lista qué ha cambiado y qué cambios rompen compatibilidad."""
    start = since or datetime.now(UTC) - timedelta(days=days)
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    changes = await vector_repo.list_changes(
        settings.qdrant_collection_active,
        since=start,
        module_prefix=module,
        breaking_only=breaking_only,
        limit=limit,
    )
    return ChangesResponse(since=start, changes=tuple(changes))
