import asyncio
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from config.settings import Settings, get_settings
from src.application.splitters.ast_python import ASTPythonSplitter
from src.application.splitters.canonical_resolver import CanonicalImportResolver
from src.application.splitters.diff_splitter import GitDiffSplitter
from src.application.splitters.mdx_parser import MDXParser
from src.application.splitters.source_chunker import SourceFileChunker
from src.domain.models.chunk import CodeChunk, DocChunk
from src.domain.models.events import CommitFileChange, PRMergedPayload, split_renames
from src.domain.models.state import SyncCheckpoint
from src.domain.ports.embedder import EmbeddingEngine
from src.domain.ports.object_store import BronzeStorage, SilverStorage
from src.domain.ports.source_host import SourceCodeHost
from src.domain.ports.state_store import StateStore
from src.domain.ports.vector_store import VectorRepository
from src.infrastructure.github.graphql_client import GitHubGraphQLClient
from src.infrastructure.github.shallow_git import ShallowGitEngine
from src.infrastructure.security.secret_scrubber import SecretScrubber

logger = logging.getLogger(__name__)

# Descargas concurrentes máximas de contenidos de ficheros por PR
_MAX_CONCURRENT_FETCHES = 8
# Ficheros por PR que devuelve la consulta GraphQL: si llega al tope, puede haber más
_GRAPHQL_FILES_LIMIT = 100


@dataclass(frozen=True)
class BackfillRequest:
    """Parámetros de entrada para el caso de uso de backfilling histórico."""

    repo_owner: str | None = None
    repo_name: str | None = None
    target_prefixes: tuple[str, ...] = ("libs/core/", "docs/")
    max_prs: int = 50
    batch_size: int = 64
    collection_name: str | None = None


@dataclass(frozen=True)
class BackfillSummary:
    """Métricas y resultado consolidado de la ejecución del backfilling."""

    prs_processed: int
    files_processed: int
    chunks_created: int
    chunks_indexed: int
    files_already_newer: int
    duration_seconds: float


class BackfillUseCase:
    """Orquesta la sincronización y vectorización histórica de código y docs hacia Bronze, Silver y Gold."""

    def __init__(
        self,
        github_client: GitHubGraphQLClient,
        bronze_storage: BronzeStorage,
        silver_storage: SilverStorage,
        vector_repo: VectorRepository,
        embedding_engine: EmbeddingEngine,
        source_host: SourceCodeHost,
        shallow_git: ShallowGitEngine | None = None,
        ast_splitter: ASTPythonSplitter | None = None,
        mdx_parser: MDXParser | None = None,
        diff_splitter: GitDiffSplitter | None = None,
        resolver: CanonicalImportResolver | None = None,
        scrubber: SecretScrubber | None = None,
        state_store: StateStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._github_client = github_client
        self._bronze_storage = bronze_storage
        self._silver_storage = silver_storage
        self._vector_repo = vector_repo
        self._embedding_engine = embedding_engine
        self._source_host = source_host
        self._state_store = state_store
        self._shallow_git = shallow_git or ShallowGitEngine()
        self._scrubber = scrubber or SecretScrubber()
        self._resolver = resolver or CanonicalImportResolver()
        self._ast_splitter = ast_splitter or ASTPythonSplitter(
            resolver=self._resolver, scrubber=self._scrubber
        )
        self._mdx_parser = mdx_parser or MDXParser(scrubber=self._scrubber)
        self._diff_splitter = diff_splitter or GitDiffSplitter(
            resolver=self._resolver, scrubber=self._scrubber
        )
        self._chunker = SourceFileChunker(self._ast_splitter, self._mdx_parser, self._resolver)
        self._settings = settings or get_settings()

    def _in_scope(self, path: str, target_prefixes: tuple[str, ...]) -> bool:
        return not self._shallow_git.is_excluded_file(path) and any(
            path.startswith(prefix) for prefix in target_prefixes
        )

    async def _changed_files(
        self, owner: str, repo: str, pr: PRMergedPayload, target_prefixes: tuple[str, ...]
    ) -> list[CommitFileChange]:
        """Ficheros del PR que interesan, con su diff y contando un renombrado como borrar y añadir.

        GraphQL no da ninguna de las dos cosas, así que se piden aparte, pero solo para los PR que tocan
        las carpetas indexadas.
        """
        listed = pr.files_changed
        # De un renombrado no se sabe aún si el nombre antiguo estaba en una carpeta indexada
        if len(listed) < _GRAPHQL_FILES_LIMIT and not any(
            f.status == "RENAMED" or self._in_scope(f.file_path, target_prefixes) for f in listed
        ):
            return []
        files = await self._source_host.fetch_pr_files(owner, repo, pr.pr_number)
        return [
            f
            for f in split_renames(files or listed)
            if self._in_scope(f.file_path, target_prefixes)
        ]

    async def _last_change(
        self, collection: str, path: str, retired: dict[str, datetime]
    ) -> datetime | None:
        """Último cambio conocido de una ruta: la versión indexada o el PR que la quitó."""
        dates = [await self._vector_repo.indexed_at(collection, path), retired.get(path)]
        return max((d for d in dates if d is not None), default=None)

    async def _retire(
        self, collection: str, path: str, merged_at: datetime, retired: dict[str, datetime]
    ) -> None:
        """Quita del índice una ruta que dejó de existir, salvo que un PR posterior la recuperase."""
        last = await self._last_change(collection, path, retired)
        if last is None or last <= merged_at:
            await self._vector_repo.delete_by_file_path(collection, path)
            retired[path] = merged_at

    async def _fetch_contents(
        self, owner: str, repo: str, paths: list[str], ref: str
    ) -> list[str | None]:
        """Descarga el contenido completo de los ficheros en la revisión indicada."""
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_FETCHES)

        async def fetch(path: str) -> str | None:
            async with semaphore:
                return await self._source_host.fetch_file_content(owner, repo, path, ref)

        return list(await asyncio.gather(*(fetch(p) for p in paths)))

    async def execute(self, request: BackfillRequest) -> BackfillSummary:
        """Ejecuta el pipeline completo de backfilling batch."""
        start_time = time.monotonic()
        target_collection = request.collection_name or self._settings.qdrant_collection_active
        owner = request.repo_owner or self._settings.github_repo_owner
        repo = request.repo_name or self._settings.github_repo_name

        # Asegurar que la colección existe en Gold
        await self._vector_repo.ensure_collection(target_collection)

        prs_processed = 0
        files_processed = 0
        chunks_created = 0
        chunks_indexed = 0
        files_already_newer = 0

        cursor: str | None = None
        previously_processed = 0
        # Los PR llegan del más nuevo al más antiguo: sin esto, uno antiguo resucitaría lo ya borrado
        retired: dict[str, datetime] = {}
        if self._state_store:
            saved_cp = await self._state_store.get_checkpoint("backfill_cursor")
            if saved_cp:
                previously_processed = saved_cp.total_processed_items
                retired = {
                    path: datetime.fromisoformat(date)
                    for path, date in saved_cp.metadata.get("retired", {}).items()
                }
                if saved_cp.cursor:
                    cursor = saved_cp.cursor
                    logger.info("Reanudando backfill desde cursor guardado: %s", cursor)

        has_next = True

        while has_next and prs_processed < request.max_prs:
            fetch_size = min(20, request.max_prs - prs_processed)
            prs, cursor, has_next = await self._github_client.fetch_merged_prs(
                owner=owner,
                repo=repo,
                page_size=fetch_size,
                cursor=cursor,
            )

            if not prs:
                break

            for pr in prs:
                if self._state_store and await self._state_store.is_pr_processed(pr.pr_number):
                    logger.info("PR #%d ya procesado según StateStore. Omitiendo.", pr.pr_number)
                    continue

                # 1. Guardar raw event en Bronze (inmutable)
                raw_payload = json.dumps(pr.model_dump(), default=str)
                await self._bronze_storage.save_raw_event(
                    event_id=f"pr_{pr.pr_number}_{pr.merge_commit_sha[:8]}",
                    year=pr.merged_at.year,
                    month=pr.merged_at.month,
                    day=pr.merged_at.day,
                    raw_payload=raw_payload,
                )

                pr_chunks: list[CodeChunk | DocChunk] = []

                # 2. Elegir qué ficheros se indexan y quitar los que el PR borró o renombró
                changed = await self._changed_files(owner, repo, pr, request.target_prefixes)
                candidates: list[CommitFileChange] = []
                for fc in changed:
                    if fc.status == "REMOVED":
                        await self._retire(target_collection, fc.file_path, pr.merged_at, retired)
                    elif self._chunker.supports(fc.file_path):
                        last = await self._last_change(target_collection, fc.file_path, retired)
                        if last is not None and last > pr.merged_at:
                            files_already_newer += 1
                        else:
                            candidates.append(fc)

                    # El diff es historial: se guarda aunque el fichero haya cambiado después
                    if fc.patch:
                        pr_chunks.extend(
                            self._diff_splitter.parse_patch_hunks(
                                file_path=fc.file_path,
                                patch_content=fc.patch,
                                commit_sha=pr.merge_commit_sha,
                                commit_date=pr.merged_at,
                                release_version="main",
                                pr_number=pr.pr_number,
                                pr_title=pr.title,
                                author=pr.author,
                                breaking_change=pr.is_breaking_change,
                            )
                        )

                # 3. Descargar el contenido completo de cada fichero en el commit de merge.
                #    El patch (diff) no es código Python/Markdown válido para el particionado.
                contents = await self._fetch_contents(
                    owner, repo, [fc.file_path for fc in candidates], pr.merge_commit_sha
                )

                for file_change, content in zip(candidates, contents, strict=True):
                    if not content or not content.strip():
                        continue
                    files_processed += 1
                    await self._vector_repo.delete_by_file_path(
                        target_collection, file_change.file_path
                    )
                    pr_chunks.extend(
                        self._chunker.chunk(
                            file_path=file_change.file_path,
                            content=content,
                            commit_sha=pr.merge_commit_sha,
                            commit_date=pr.merged_at,
                            pr_number=pr.pr_number,
                            pr_title=pr.title,
                            author=pr.author,
                            breaking_change=pr.is_breaking_change,
                        )
                    )

                chunks_created += len(pr_chunks)

                if pr_chunks:
                    # 4. Persistir en Silver (Delta Lake)
                    await self._silver_storage.append_chunks(pr_chunks)

                    # 5. Generar embeddings y hacer Upsert por lotes en Gold (Qdrant)
                    for i in range(0, len(pr_chunks), request.batch_size):
                        batch = pr_chunks[i : i + request.batch_size]
                        texts = [c.content for c in batch]

                        # Inferencia CPU fuera del event loop
                        dense_vectors = await asyncio.to_thread(
                            self._embedding_engine.embed_dense, texts
                        )
                        sparse_vectors = await asyncio.to_thread(
                            self._embedding_engine.embed_sparse, texts
                        )

                        inserted = await self._vector_repo.upsert_chunks(
                            collection_name=target_collection,
                            chunks=batch,
                            dense_vectors=dense_vectors,
                            sparse_vectors=sparse_vectors,
                        )
                        chunks_indexed += inserted
                if self._state_store:
                    await self._state_store.record_processed_pr(pr.pr_number, pr.merge_commit_sha)

                prs_processed += 1

            if self._state_store and prs:
                last_pr = prs[-1]
                await self._state_store.save_checkpoint(
                    SyncCheckpoint(
                        checkpoint_id="backfill_cursor",
                        last_commit_sha=last_pr.merge_commit_sha,
                        cursor=cursor,
                        last_synced_at=datetime.now(UTC),
                        total_processed_items=previously_processed + prs_processed,
                        metadata={
                            "collection": target_collection,
                            "retired": {path: d.isoformat() for path, d in retired.items()},
                        },
                    )
                )

        duration = time.monotonic() - start_time
        return BackfillSummary(
            prs_processed=prs_processed,
            files_processed=files_processed,
            chunks_created=chunks_created,
            chunks_indexed=chunks_indexed,
            files_already_newer=files_already_newer,
            duration_seconds=duration,
        )
