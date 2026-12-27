"""Símbolos por nombre y lista de cambios, sobre un índice en memoria."""

import json
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from src.application.use_cases.ingest_event import IngestEventUseCase
from src.application.use_cases.search_code import SearchCodeUseCase
from src.domain.models.search import SearchFilters, SearchQuery
from src.infrastructure.vector.qdrant_adapter import QdrantVectorAdapter
from src.interfaces.api.app import app
from src.interfaces.api.v1.health import set_health_vector_repo
from src.interfaces.client import AsyncRadarClient
from src.interfaces.mcp.server import create_server
from tests.unit.conftest import FakeEmbedder

ACTIVE = "langchain_radar_active"
NOW = datetime.now(UTC).replace(microsecond=0)
CHAT = '''class ChatModel:
    """Modelo de chat."""

    def invoke(self, text: str) -> str:
        return text

    def bind_tools(self, tools: list[str]) -> "ChatModel":
        return self
'''


async def ingest(
    index: QdrantVectorAdapter, number: int, age: int, files: list[dict[str, Any]], title: str
) -> None:
    """Pasa un PR por el worker, igual que cuando avisa GitHub."""
    host = AsyncMock()
    contents = {f["filename"]: f.pop("content", None) for f in files}
    host.fetch_file_content.side_effect = lambda _o, _r, path, _ref: contents[path]
    use_case = IngestEventUseCase(
        silver_storage=AsyncMock(),
        vector_repo=index,
        embedding_engine=FakeEmbedder(),
        source_host=host,
    )
    pr = {
        "number": number,
        "title": title,
        "merged": True,
        "merged_at": (NOW - timedelta(days=age)).isoformat(),
        "merge_commit_sha": f"{number:040d}",
        "user": {"login": "dev"},
        "files": files,
    }
    event = {"action": "closed", "pull_request": pr}
    assert await use_case.process_stream_message("s", "g", "1-0", {"payload": json.dumps(event)})


def patch(text: str) -> str:
    return f"@@ -1,2 +1,2 @@ class ChatModel:\n-antes\n+{text}"


@pytest.fixture
async def filled(index: QdrantVectorAdapter) -> AsyncIterator[QdrantVectorAdapter]:
    chat, tools = (
        "libs/core/langchain_core/chat.py",
        "libs/core/langchain_core/tools.py",
    )
    await ingest(
        index,
        1,
        20,
        [
            {"filename": chat, "status": "added", "patch": patch("uno"), "content": "x = 1\n"},
            {
                "filename": tools,
                "status": "added",
                "patch": patch("uno"),
                "content": "def tool(name: str) -> str:\n    return name\n",
            },
        ],
        "feat: primer modelo",
    )
    await ingest(
        index,
        2,
        5,
        [{"filename": chat, "status": "modified", "patch": patch("dos"), "content": CHAT}],
        "refactor!: cambia ChatModel",
    )
    await ingest(
        index,
        3,
        1,
        [{"filename": tools, "status": "removed", "patch": patch("tres")}],
        "chore: quita tools",
    )
    yield index


@pytest.fixture
def served(filled: QdrantVectorAdapter) -> Iterator[QdrantVectorAdapter]:
    set_health_vector_repo(filled)
    yield filled
    set_health_vector_repo(None)


def radar() -> AsyncRadarClient:
    """Cliente de verdad contra la API en memoria."""
    client = AsyncRadarClient(base_url="http://localhost")
    client._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    )
    return client


@pytest.mark.usefixtures("served")
async def test_symbol_by_full_or_short_name() -> None:
    client = radar()
    [model] = (await client.get_symbol("ChatModel")).matches
    assert model.entity_type == "class"
    assert model.members == ("invoke", "bind_tools")
    assert model.pr_number == 2
    [full] = (await client.get_symbol("ChatModel.bind_tools")).matches
    [short] = (await client.get_symbol("bind_tools")).matches
    assert full == short
    assert "def bind_tools" in short.content
    # Ni trozos de nombre ni lo que ya se borró del repositorio
    for missing in ("tools", "Chat", "tool"):
        assert (await client.get_symbol(missing)).matches == ()


@pytest.mark.usefixtures("served")
async def test_changes_keep_every_pr_of_a_file() -> None:
    client = radar()
    changes = (await client.get_changes(days=30)).changes
    assert [c.pr_number for c in changes] == [3, 2, 1]
    assert [c.breaking_change for c in changes] == [False, True, False]
    assert len(changes[2].files) == 2
    assert [c.pr_number for c in (await client.get_changes()).changes] == [3, 2]
    tools = await client.get_changes(days=30, module="langchain_core.tools")
    assert [c.pr_number for c in tools.changes] == [3, 1]
    breaking = await client.get_changes(days=30, breaking_only=True)
    assert [c.pr_number for c in breaking.changes] == [2]
    assert len((await client.get_changes(days=30, limit=1)).changes) == 1


@pytest.mark.usefixtures("served")
async def test_changes_since_a_date_without_time_zone() -> None:
    since = (NOW - timedelta(days=3)).replace(tzinfo=None)
    changes = await radar().get_changes(since=since)
    assert [c.pr_number for c in changes.changes] == [3]
    assert changes.since.tzinfo is not None


async def test_repeating_a_pr_does_not_duplicate_its_diffs(filled: QdrantVectorAdapter) -> None:
    before = len(await filled.list_chunk_ids(ACTIVE))
    chat = "libs/core/langchain_core/chat.py"
    files = [{"filename": chat, "status": "modified", "patch": patch("dos"), "content": CHAT}]
    await ingest(filled, 2, 5, files, "refactor!: cambia ChatModel")
    assert len(await filled.list_chunk_ids(ACTIVE)) == before


@pytest.mark.parametrize(
    ("include_diffs", "entity_type", "with_diffs"),
    [(False, None, False), (True, None, True), (False, "diff_hunk", True)],
)
async def test_search_only_shows_diffs_when_asked(
    filled: QdrantVectorAdapter, include_diffs: bool, entity_type: str | None, with_diffs: bool
) -> None:
    search = SearchCodeUseCase(filled, FakeEmbedder(), AsyncMock())
    response = await search.execute(
        SearchQuery(
            query="ChatModel",
            limit=20,
            use_reranker=False,
            include_diffs=include_diffs,
            filters=SearchFilters(entity_type=entity_type),
        )
    )
    assert response.results
    assert any("#" in r.entity_name for r in response.results) is with_diffs


async def call(tool: str, **arguments: Any) -> str:
    from mcp import Client

    async with Client(create_server("http://localhost", client=radar())) as client:
        result = await client.call_tool(tool, arguments)
    text = "\n".join(getattr(c, "text", "") for c in result.content)
    return f"ERROR {text}" if result.is_error else text


@pytest.mark.usefixtures("served")
async def test_mcp_symbol() -> None:
    text = await call("get_symbol", name=" ChatModel ")
    assert text.startswith("## ChatModel (class)")
    assert "Import: `from langchain_core" in text
    assert "libs/core/langchain_core/chat.py:1, actualizado el" in text
    assert "en el PR #2" in text
    assert "Métodos: invoke, bind_tools" in text
    assert "```python\n" in text
    assert "no está en el índice" in await call("get_symbol", name="Nada")


@pytest.mark.usefixtures("served")
async def test_mcp_changes() -> None:
    text = await call("recent_changes", days=30)
    assert "#2 refactor!: cambia ChatModel **[rompe" in text
    assert text.index("#3") < text.index("#2") < text.index("#1")
    assert "No hay cambios" in await call("recent_changes", module="langchain_core.nada")
