from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
import respx
from mcp import Client

from src.domain.models.search import SearchResultItem
from src.interfaces.client import RadarClient
from src.interfaces.mcp.server import create_server, format_result, main, serve

API = "http://radar.test:8000"


def result(**changes: Any) -> SearchResultItem:
    base = SearchResultItem(
        chunk_id=uuid4(),
        hybrid_score=0.9,
        entity_name="ChatModel.stream",
        canonical_import="from langchain_core.chat import ChatModel",
        file_path="libs/core/chat.py",
        release_version="main",
        last_updated=datetime(2026, 12, 1, tzinfo=UTC),
        content="def stream(self): ...",
        pr_number=9,
    )
    return base.model_copy(update=changes)


async def call(tool: str, **arguments: Any) -> tuple[bool, str]:
    async with Client(create_server(API)) as client:
        response = await client.call_tool(tool, arguments)
    return bool(response.is_error), "\n".join(getattr(c, "text", "") for c in response.content)


async def test_tools_and_instructions() -> None:
    async with Client(create_server(API)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"search_langchain", "get_symbol", "recent_changes", "index_status"}
    assert all(t.description for t in tools.values())


@respx.mock
async def test_search_tool_passes_filters_and_formats_results() -> None:
    body = {
        "query": "stream",
        "took_ms": 1.0,
        "timings": {"hybrid_retrieval_ms": 1.0},
        "total_hits": 1,
        "results": [result(is_deprecated=True).model_dump(mode="json")],
    }
    route = respx.post(f"{API}/api/v1/search").mock(return_value=httpx.Response(200, json=body))
    failed, text = await call("search_langchain", query="stream", module="langchain_core", limit=99)
    assert not failed
    assert "Import: `from langchain_core.chat import ChatModel`" in text
    assert "libs/core/chat.py, actualizado el 2026-12-01 en el PR #9" in text
    assert "Obsoleto" in text
    sent = route.calls.last.request.content.decode()
    assert '"limit":10' in sent.replace(" ", "")
    assert "langchain_core" in sent

    route.mock(return_value=httpx.Response(200, json=body | {"results": [], "total_hits": 0}))
    assert "Sin resultados" in (await call("search_langchain", query="nada"))[1]


@respx.mock
async def test_index_status_tool() -> None:
    status = {
        "last_synced_at": "2026-12-20T10:00:00Z",
        "last_commit_sha": "abcdef1234567890",
        "total_processed_prs": 51,
    }
    respx.get(f"{API}/api/v1/status/sync").mock(return_value=httpx.Response(200, json=status))
    _, text = await call("index_status")
    assert "2026-12-20" in text
    assert "abcdef1234\n" in text
    assert "51" in text


@respx.mock
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"side_effect": httpx.ConnectError("no")}, f"no responde en {API}"),
        ({"return_value": httpx.Response(500)}, "error 500"),
    ],
)
async def test_api_problems_are_explained(reply: dict[str, Any], expected: str) -> None:
    respx.get(f"{API}/api/v1/symbols/ChatModel").mock(**reply)
    failed, text = await call("get_symbol", name="ChatModel")
    assert failed
    assert expected in text


def test_long_or_fenced_content_stays_inside_its_block() -> None:
    text = format_result(result(content="```python\nx\n```\n" * 40, file_path="docs/a.mdx"))
    assert "````markdown\n" in text
    assert text.endswith("\n````")
    assert "(60 líneas más)" in text


def test_serve_only_listens_on_this_machine() -> None:
    with patch("src.interfaces.mcp.server.MCPServer.run") as run:
        serve(API)
        run.assert_called_once_with("stdio")
        serve(API, http_port=8765)
        run.assert_called_with("streamable-http", host="127.0.0.1", port=8765)


def test_main_reads_the_api_address() -> None:
    with (
        patch("sys.argv", ["server", "--api-url", API]),
        patch("src.interfaces.mcp.server.serve") as start,
    ):
        main()
    start.assert_called_once_with(api_url=API, http_port=None)


@respx.mock
def test_sync_client_symbols_and_changes() -> None:
    respx.get(f"{API}/api/v1/symbols/a%2Fb").mock(
        return_value=httpx.Response(200, json={"name": "a/b", "matches": []})
    )
    changes = respx.get(f"{API}/api/v1/changes").mock(
        return_value=httpx.Response(200, json={"since": "2026-12-01T00:00:00Z", "changes": []})
    )
    with RadarClient(base_url=API) as client:
        assert client.get_symbol("a/b").matches == ()
        client.get_changes(since=datetime(2026, 12, 1, tzinfo=UTC), module="langchain_core")
    params = changes.calls.last.request.url.params
    assert params["module"] == "langchain_core"
    assert params["since"].startswith("2026-12-01")
