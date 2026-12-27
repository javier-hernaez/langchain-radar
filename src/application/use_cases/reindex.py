import asyncio
import logging
import time
from dataclasses import dataclass

from src.domain.exceptions import VectorStoreError
from src.domain.ports.embedder import EmbeddingEngine
from src.domain.ports.vector_store import VectorRepository

logger = logging.getLogger(__name__)

# Repasos de la copia antes de rendirse, si el índice sigue cambiando mientras se copia
_MAX_PASSES = 5


@dataclass(frozen=True)
class ReindexSummary:
    """Resultado de una reindexación."""

    previous_collection: str
    new_collection: str
    chunks_copied: int
    swapped: bool
    duration_seconds: float


class ReindexUseCase:
    """Vuelve a calcular los vectores de todo el índice en una colección nueva y la pone en servicio.

    El texto de cada fragmento ya está guardado en Qdrant, así que no hace falta volver a GitHub. La
    colección en uso sigue respondiendo mientras dura la copia, y el alias solo cambia si la nueva ha
    quedado completa.
    """

    def __init__(self, vector_repo: VectorRepository, embedding_engine: EmbeddingEngine) -> None:
        self._vector_repo = vector_repo
        self._embedding_engine = embedding_engine

    async def execute(
        self, active: str, new_collection: str, batch_size: int = 64, swap: bool = True
    ) -> ReindexSummary:
        start = time.monotonic()
        if await self._vector_repo.resolve_collection(new_collection):
            raise VectorStoreError(
                f"La colección '{new_collection}' ya existe: usa otra etiqueta de versión",
                {"collection_name": new_collection},
            )
        source = await self._vector_repo.resolve_collection(active)
        if source is None:
            raise VectorStoreError(
                f"No hay nada que reindexar: '{active}' no existe", {"collection_name": active}
            )

        await self._vector_repo.ensure_collection(new_collection)
        copied: set[str] = set()
        # El worker puede indexar un PR a mitad de la copia: se repasa hasta que las dos coincidan
        for _ in range(_MAX_PASSES):
            if not await self._sync(source, new_collection, copied, batch_size):
                break
        else:
            raise VectorStoreError(
                "El índice cambia más deprisa de lo que se copia: para el worker y repite",
                {"collection_name": source},
            )
        if not copied:
            raise VectorStoreError(
                f"'{source}' está vacía: no se cambia el alias", {"collection_name": source}
            )

        if swap:
            await self._vector_repo.switch_alias(
                alias_name=active, target_collection=new_collection
            )
            # Lo que el worker escribiera entre el último repaso y el cambio de alias
            if source != active:
                await self._sync(source, new_collection, copied, batch_size)
        return ReindexSummary(
            previous_collection=source,
            new_collection=new_collection,
            chunks_copied=len(copied),
            swapped=swap,
            duration_seconds=time.monotonic() - start,
        )

    async def _sync(self, source: str, target: str, copied: set[str], batch_size: int) -> bool:
        """Lleva a la colección nueva lo que ha cambiado en la de origen. False si no había nada."""
        current = await self._vector_repo.list_chunk_ids(source)
        stale = sorted(copied - current)
        if stale:
            await self._vector_repo.delete_chunks(target, stale)
            copied.difference_update(stale)
        missing = sorted(current - copied)
        for i in range(0, len(missing), batch_size):
            copied |= await self._copy(source, target, missing[i : i + batch_size])
            logger.info("Reindexados %d de %d fragmentos", len(copied), len(current))
        return bool(stale or missing)

    async def _copy(self, source: str, target: str, ids: list[str]) -> set[str]:
        chunks = await self._vector_repo.read_chunks(source, ids)
        if not chunks:
            return set()
        texts = [c.content for c in chunks]
        dense = await asyncio.to_thread(self._embedding_engine.embed_dense, texts)
        sparse = await asyncio.to_thread(self._embedding_engine.embed_sparse, texts)
        await self._vector_repo.upsert_chunks(
            target, chunks, dense_vectors=dense, sparse_vectors=sparse
        )
        return {str(c.metadata.chunk_id) for c in chunks}
