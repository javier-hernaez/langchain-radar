import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from config.settings import Settings, get_settings
from src.application.use_cases.reindex import ReindexSummary
from src.domain.exceptions import VectorStoreError
from src.domain.models.state import SyncCheckpoint
from src.infrastructure.state.redis_state import RedisStateStore
from src.interfaces.api.app import app
from src.interfaces.api.v1 import health


@pytest.fixture
def services() -> Iterator[tuple[AsyncMock, AsyncMock]]:
    """Qdrant y Redis de mentira."""
    vector, state = AsyncMock(), AsyncMock()
    vector.resolve_collection.return_value = "langchain_radar_v1"
    state.get_checkpoint.return_value = None
    state.get_processed_pr_count.return_value = 15
    health.set_health_vector_repo(vector)
    health.set_health_state_store(state)
    yield vector, state
    health.set_health_vector_repo(None)
    health.set_health_state_store(None)


@pytest.mark.usefixtures("services")
async def test_health_asks_every_service() -> None:
    async with api() as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["components"] == {
        "api": "healthy",
        "qdrant": "healthy",
        "redis": "healthy",
    }


async def test_health_says_which_service_is_down(
    services: tuple[AsyncMock, AsyncMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hang() -> int:
        await asyncio.sleep(60)
        return 0

    vector, state = services
    monkeypatch.setattr(health, "_PROBE_SECONDS", 0.01)
    vector.resolve_collection.side_effect = VectorStoreError("sin conexión")
    state.get_processed_pr_count.side_effect = hang
    async with api() as client:
        response = await client.get("/api/v1/health")
    # La API sigue en marcha: quien la vigile no tiene que reiniciarla porque falle otro servicio
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["components"] == {
        "api": "healthy",
        "qdrant": "unavailable",
        "redis": "unavailable",
    }


@pytest.mark.parametrize("latest", ["backfill_cursor", "stream_consumer"])
async def test_sync_status_shows_the_latest_checkpoint(
    services: tuple[AsyncMock, AsyncMock], latest: str
) -> None:
    now = datetime.now(UTC)

    def checkpoint(name: str) -> SyncCheckpoint:
        recent = name == latest
        return SyncCheckpoint(
            checkpoint_id=name,
            last_commit_sha=("a" if recent else "b") * 40,
            last_synced_at=now if recent else now - timedelta(days=1),
        )

    services[1].get_checkpoint.side_effect = checkpoint
    async with api() as client:
        response = await client.get("/api/v1/status/sync")
    assert response.status_code == 200
    data = response.json()
    assert data["active_collection"] == "langchain_radar_active"
    assert "stream_key" in data
    assert data["total_processed_prs"] == 15
    assert data["last_commit_sha"] == "a" * 40


def reindex_headers() -> dict[str, str]:
    return {"Authorization": "Bearer clave-de-prueba"}


@pytest.fixture
def reindex(monkeypatch: pytest.MonkeyPatch) -> Iterator[AsyncMock]:
    """Reindexación de mentira, sin restos de otras pruebas."""
    monkeypatch.setattr(health, "_reindex_status", None)
    monkeypatch.setattr(health, "_reindex_task", None)
    use_case = AsyncMock()
    vector = AsyncMock()
    vector.resolve_collection.return_value = "langchain_radar_v1"
    health.set_reindex_use_case(use_case)
    health.set_health_vector_repo(vector)
    health.set_health_state_store(RedisStateStore())
    app.dependency_overrides[get_settings] = lambda: Settings(SECRET_KEY="clave-de-prueba")
    yield use_case
    app.dependency_overrides.clear()
    health.set_reindex_use_case(None)
    health.set_health_vector_repo(None)
    health.set_health_state_store(None)


def api() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")


async def test_admin_reindex_requires_token(reindex: AsyncMock) -> None:
    body = {"new_version_tag": "202610_v2"}
    async with api() as client:
        assert (await client.post("/api/v1/admin/reindex", json=body)).status_code == 401
        wrong = {"Authorization": "Bearer wrong_token"}
        res = await client.post("/api/v1/admin/reindex", headers=wrong, json=body)
        assert res.status_code == 403
    assert not reindex.execute.called


async def test_admin_is_off_without_a_secret_key(reindex: AsyncMock) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(SECRET_KEY="")
    async with api() as client:
        for token in ("", "dev-secret-key-change-in-production"):
            res = await client.post(
                "/api/v1/admin/reindex",
                headers={"Authorization": f"Bearer {token}"},
                json={"new_version_tag": "v2"},
            )
            assert res.status_code == 503
    assert not reindex.execute.called


async def test_admin_reindex_runs_in_background_one_at_a_time(reindex: AsyncMock) -> None:
    finish = asyncio.Event()

    async def execute(active: str, new_collection: str) -> ReindexSummary:
        await finish.wait()
        return ReindexSummary(active, new_collection, 42, True, 0.1)

    reindex.execute.side_effect = execute
    body = {"new_version_tag": "202610_v2"}
    async with api() as client:
        started = await client.post("/api/v1/admin/reindex", headers=reindex_headers(), json=body)
        assert started.status_code == 202
        assert started.json()["status"] == "running"
        assert started.json()["collection"] == "langchain_radar_202610_v2"

        again = await client.post("/api/v1/admin/reindex", headers=reindex_headers(), json=body)
        assert again.status_code == 409

        finish.set()
        assert health._reindex_task is not None
        await health._reindex_task
        status = (await client.get("/api/v1/status/sync")).json()
    assert status["resolved_collection"] == "langchain_radar_v1"
    assert status["reindex"]["status"] == "completed"
    assert status["reindex"]["chunks_copied"] == 42


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (VectorStoreError("La colección 'x' ya existe"), "La colección 'x' ya existe"),
        (RuntimeError("detalle interno"), "RuntimeError"),
    ],
)
async def test_admin_reindex_failure_is_visible(
    reindex: AsyncMock, error: Exception, shown: str
) -> None:
    reindex.execute.side_effect = error
    async with api() as client:
        await client.post(
            "/api/v1/admin/reindex", headers=reindex_headers(), json={"new_version_tag": "v2"}
        )
        assert health._reindex_task is not None
        await health._reindex_task
        status = (await client.get("/api/v1/status/sync")).json()
    assert status["reindex"]["status"] == "failed"
    assert status["reindex"]["error"] == shown


async def test_admin_reindex_rejects_odd_names(reindex: AsyncMock) -> None:
    async with api() as client:
        res = await client.post(
            "/api/v1/admin/reindex", headers=reindex_headers(), json={"new_version_tag": "../x"}
        )
    assert res.status_code == 422
    assert not reindex.execute.called
