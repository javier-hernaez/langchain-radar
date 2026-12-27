"""El backfill recorre los PR del más nuevo al más antiguo y el índice debe quedar como el repositorio hoy."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.application.use_cases.backfill import BackfillRequest, BackfillUseCase
from src.domain.models.events import CommitFileChange, PRMergedPayload
from src.infrastructure.state.redis_state import RedisStateStore
from src.infrastructure.vector.qdrant_adapter import QdrantVectorAdapter
from tests.unit.conftest import FakeEmbedder

ACTIVE = "langchain_radar_active"


def day(n: int) -> datetime:
    return datetime(2026, 11, n, 12, tzinfo=UTC)


class FakeRepo:
    """Repositorio de mentira: lista de PR y contenido de cada fichero en cada commit."""

    def __init__(self) -> None:
        self.prs: list[PRMergedPayload] = []
        self.files: dict[int, list[CommitFileChange]] = {}
        self.contents: dict[tuple[str, str], str] = {}
        self.listed: list[int] = []

    def merge(self, number: int, merged_at: datetime, *changes: CommitFileChange, **code: str):  # type: ignore[no-untyped-def]
        sha = f"{number:040d}"
        self.files[number] = list(changes)
        for change in changes:
            stem = change.file_path.rsplit("/", 1)[-1].removesuffix(".py")
            if stem in code:
                self.contents[(change.file_path, sha)] = code[stem]
        self.prs.insert(
            0,
            PRMergedPayload(
                pr_number=number,
                title=f"PR {number}",
                author="dev",
                merged_at=merged_at,
                head_branch="b",
                merge_commit_sha=sha,
                # GraphQL no da ni el diff ni el nombre anterior
                files_changed=tuple(
                    CommitFileChange(file_path=c.file_path, status=c.status) for c in changes
                ),
            ),
        )

    async def fetch_merged_prs(self, **kwargs: Any) -> tuple[list[PRMergedPayload], str, bool]:
        start = int(kwargs["cursor"] or 0)
        end = start + kwargs["page_size"]
        return self.prs[start:end], str(end), end < len(self.prs)

    async def fetch_pr_files(self, _owner: str, _repo: str, number: int) -> list[CommitFileChange]:
        self.listed.append(number)
        return self.files[number]

    async def fetch_file_content(self, _o: str, _r: str, path: str, ref: str) -> str | None:
        return self.contents.get((path, ref))


def change(path: str, status: Any = "MODIFIED", previous: str | None = None) -> CommitFileChange:
    return CommitFileChange(
        file_path=path,
        status=status,
        patch=f"@@ -1 +1 @@\n-{path} antes\n+{path} después",
        previous_filename=previous,
    )


def backfill(repo: FakeRepo, index: QdrantVectorAdapter, state: RedisStateStore) -> BackfillUseCase:
    return BackfillUseCase(
        github_client=repo,  # type: ignore[arg-type]
        bronze_storage=AsyncMock(),
        silver_storage=AsyncMock(),
        vector_repo=index,
        embedding_engine=FakeEmbedder(),
        source_host=repo,
        state_store=state,
    )


async def symbols(index: QdrantVectorAdapter, name: str) -> list[str]:
    return [m.content for m in await index.find_symbol(ACTIVE, name)]


async def test_only_the_latest_version_of_a_file_is_indexed(index: QdrantVectorAdapter) -> None:
    repo = FakeRepo()
    path = "libs/core/chat.py"
    repo.merge(1, day(1), change(path, "ADDED"), chat="def ask() -> int:\n    return 1\n")
    repo.merge(2, day(2), change(path), chat="def ask() -> int:\n    return 2\n")
    # Creado después pero fusionado antes: GitHub lo lista primero
    repo.merge(3, datetime(2026, 11, 1, 18, tzinfo=UTC), change(path), chat="def ask(): ...\n")

    summary = await backfill(repo, index, RedisStateStore()).execute(BackfillRequest(max_prs=10))

    [current] = await symbols(index, "ask")
    assert "return 2" in current
    assert summary.files_already_newer == 1
    # El historial sí conserva los tres
    changes = await index.list_changes(ACTIVE, since=day(1).replace(hour=0))
    assert [c.pr_number for c in changes] == [2, 3, 1]


async def test_deleted_and_renamed_files_do_not_come_back(index: QdrantVectorAdapter) -> None:
    repo = FakeRepo()
    gone, old, new = "libs/core/gone.py", "libs/core/old.py", "libs/core/new.py"
    outside = "libs/core/moved.py"
    code = "def {}(): ...\n"
    repo.merge(1, day(1), change(gone, "ADDED"), gone=code.format("removed_function"))
    repo.merge(2, day(2), change(old, "ADDED"), old=code.format("renamed_function"))
    repo.merge(3, day(3), change(outside, "ADDED"), moved=code.format("moved_function"))
    repo.merge(4, day(4), change(gone, "REMOVED"))
    repo.merge(5, day(5), change(new, "RENAMED", old), new=code.format("renamed_function"))
    repo.merge(6, day(6), change("libs/partners/moved.py", "RENAMED", outside))

    # En dos tandas: lo borrado en la primera se recuerda en la segunda
    state = RedisStateStore()
    await backfill(repo, index, state).execute(BackfillRequest(max_prs=3))
    await backfill(repo, index, state).execute(BackfillRequest(max_prs=3))

    assert await symbols(index, "removed_function") == []
    assert await symbols(index, "moved_function") == []
    [match] = await index.find_symbol(ACTIVE, "renamed_function")
    assert match.file_path == new


async def test_running_twice_does_not_duplicate(index: QdrantVectorAdapter) -> None:
    repo = FakeRepo()
    repo.merge(1, day(1), change("libs/core/a.py", "ADDED"), a="def first(): ...\n")
    await backfill(repo, index, RedisStateStore()).execute(BackfillRequest(max_prs=5))
    before = len(await index.list_chunk_ids(ACTIVE))
    await backfill(repo, index, RedisStateStore()).execute(BackfillRequest(max_prs=5))
    assert before == 2  # la función y su diff
    assert len(await index.list_chunk_ids(ACTIVE)) == before


async def test_prs_outside_the_indexed_folders_cost_no_requests(index: QdrantVectorAdapter) -> None:
    repo = FakeRepo()
    repo.merge(1, day(1), change("libs/partners/x.py"))
    await backfill(repo, index, RedisStateStore()).execute(BackfillRequest(max_prs=5))
    assert repo.listed == []


@pytest.mark.parametrize("status", ["ADDED", "MODIFIED"])
async def test_file_list_falls_back_to_graphql(index: QdrantVectorAdapter, status: Any) -> None:
    repo = FakeRepo()
    repo.merge(1, day(1), change("libs/core/a.py", status), a="def first(): ...\n")
    repo.files[1] = []  # la API REST no ha encontrado el PR
    await backfill(repo, index, RedisStateStore()).execute(BackfillRequest(max_prs=5))
    assert len(await symbols(index, "first")) == 1
