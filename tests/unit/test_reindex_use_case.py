import uuid
from datetime import UTC, datetime

import pytest
from qdrant_client import QdrantClient

from src.application.use_cases.reindex import ReindexUseCase
from src.domain.exceptions import VectorStoreError
from src.domain.models.chunk import ChunkMetadata, CodeChunk, DocChunk
from src.infrastructure.vector.qdrant_adapter import QdrantVectorAdapter
from tests.unit.conftest import FakeEmbedder

ACTIVE = "langchain_radar_active"


def chunk(name: str, doc: bool = False) -> CodeChunk | DocChunk:
    metadata = ChunkMetadata(
        chunk_id=uuid.uuid4(),
        parent_chunk_id=uuid.uuid4(),
        file_path=f"libs/core/{name}.py",
        canonical_import=f"from langchain_core import {name}",
        module_name=f"langchain_core.{name}",
        entity_type="doc_section" if doc else "function",
        entity_name=name,
        commit_sha="a" * 40,
        commit_date=datetime(2026, 11, 1, tzinfo=UTC),
        semver_minor=3,
        pr_number=7,
        pr_title="Título",
        author="dev",
        breaking_change=True,
        content_hash="b" * 64,
    )
    if doc:
        return DocChunk(content=name, start_line=2, end_line=9, metadata=metadata)
    return CodeChunk(
        content=f"# cabecera\n{name}", raw_code=name, start_line=2, end_line=9, metadata=metadata
    )


async def fill(index: QdrantVectorAdapter, collection: str, *chunks: CodeChunk | DocChunk) -> None:
    embedder = FakeEmbedder()
    texts = [c.content for c in chunks]
    await index.ensure_collection(collection)
    await index.upsert_chunks(
        collection, list(chunks), embedder.embed_dense(texts), embedder.embed_sparse(texts)
    )


async def test_reindex_copies_everything_and_takes_over_the_name(
    index: QdrantVectorAdapter, qdrant: QdrantClient
) -> None:
    # Así queda una instalación recién hecha: el nombre del alias es una colección de verdad
    chunks = [chunk("uno"), chunk("dos"), chunk("guia", doc=True)]
    await fill(index, ACTIVE, *chunks)
    new_model = FakeEmbedder(seed="otro modelo", dimension=6)
    target = QdrantVectorAdapter(client=qdrant, dimension=6)

    summary = await ReindexUseCase(target, new_model).execute(ACTIVE, "radar_v2", batch_size=2)

    assert (summary.chunks_copied, summary.swapped) == (3, True)
    assert await index.resolve_collection(ACTIVE) == "radar_v2"
    copied = await index.read_chunks(ACTIVE, [str(c.metadata.chunk_id) for c in chunks])
    assert {c.metadata.entity_name: c for c in copied} == {
        c.metadata.entity_name: c for c in chunks
    }
    [hit] = await index.search_hybrid(
        ACTIVE, new_model.embed_dense(["# cabecera\nuno"])[0], limit=1
    )
    assert hit.entity_name == "uno"


async def test_second_reindex_keeps_the_previous_collection(index: QdrantVectorAdapter) -> None:
    await fill(index, ACTIVE, chunk("uno"))
    use_case = ReindexUseCase(index, FakeEmbedder())
    await use_case.execute(ACTIVE, "radar_v2")
    summary = await use_case.execute(ACTIVE, "radar_v3")
    assert summary.previous_collection == "radar_v2"
    assert await index.resolve_collection("radar_v2") == "radar_v2"  # para poder volver atrás


async def test_reindex_without_swap_leaves_the_index_alone(index: QdrantVectorAdapter) -> None:
    await fill(index, ACTIVE, chunk("uno"))
    await ReindexUseCase(index, FakeEmbedder()).execute(ACTIVE, "radar_v2", swap=False)
    assert await index.resolve_collection(ACTIVE) == ACTIVE
    assert len(await index.list_chunk_ids("radar_v2")) == 1


async def test_reindex_refuses_to_leave_an_empty_index(index: QdrantVectorAdapter) -> None:
    use_case = ReindexUseCase(index, FakeEmbedder())
    with pytest.raises(VectorStoreError, match="no existe"):
        await use_case.execute(ACTIVE, "radar_v2")
    await index.ensure_collection(ACTIVE)
    with pytest.raises(VectorStoreError, match="vacía"):
        await use_case.execute(ACTIVE, "radar_v2")
    with pytest.raises(VectorStoreError, match="ya existe"):
        await use_case.execute(ACTIVE, "radar_v2")
    assert await index.resolve_collection(ACTIVE) == ACTIVE


class BusyIndex(QdrantVectorAdapter):
    """Índice en el que el worker escribe y borra mientras dura la copia."""

    def __init__(self, client: QdrantClient, rounds: int) -> None:
        super().__init__(client=client, dimension=4)
        self.rounds = rounds
        self.recent: list[CodeChunk | DocChunk] = []

    async def list_chunk_ids(self, collection_name: str) -> set[str]:
        ids = await super().list_chunk_ids(collection_name)
        if self.rounds:
            self.rounds -= 1
            if len(self.recent) == 2:  # retira algo que ya dio tiempo a copiar
                old = self.recent.pop(0)
                await self.delete_chunks(collection_name, [str(old.metadata.chunk_id)])
            self.recent.append(chunk(f"nuevo_{self.rounds}"))
            await fill(self, collection_name, self.recent[-1])
        return ids


async def test_reindex_catches_up_with_the_worker(qdrant: QdrantClient) -> None:
    index = BusyIndex(qdrant, rounds=0)
    await fill(index, "radar_v1", chunk("uno"))
    await index.switch_alias(ACTIVE, "radar_v1")
    index.rounds = 3

    await ReindexUseCase(index, FakeEmbedder()).execute(ACTIVE, "radar_v2")

    assert await index.list_chunk_ids("radar_v2") == await index.list_chunk_ids("radar_v1")


async def test_reindex_gives_up_if_the_index_never_settles(qdrant: QdrantClient) -> None:
    index = BusyIndex(qdrant, rounds=0)
    await fill(index, ACTIVE, chunk("uno"))
    index.rounds = 50
    with pytest.raises(VectorStoreError, match="para el worker"):
        await ReindexUseCase(index, FakeEmbedder()).execute(ACTIVE, "radar_v2")
    assert await index.resolve_collection(ACTIVE) == ACTIVE
