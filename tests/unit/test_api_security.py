"""Lo que la API no debe permitir aunque alguien llegue a ella."""

import asyncio
import re
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from config.settings import Settings
from src.interfaces.api.app import create_app
from src.interfaces.api.security import WorkLimiter
from src.interfaces.api.v1.search import set_search_use_case
from src.interfaces.api.v1.webhook import set_dependencies


def client(**settings: str) -> TestClient:
    return TestClient(create_app(Settings(**settings)), base_url="http://localhost")  # type: ignore[arg-type]


def test_only_answers_to_its_own_names() -> None:
    """Una web que apunte su dominio a este equipo no puede leer el índice."""
    api = client()
    for own in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000"):
        assert api.get("/api/v1/health", headers={"Host": own}).status_code == 200
    for foreign in ("mala.example", "localhost.mala.example", "192.168.1.5"):
        assert api.get("/api/v1/health", headers={"Host": foreign}).status_code == 400

    published = client(ALLOWED_HOSTS="radar.example.com")
    assert published.get("/", headers={"Host": "radar.example.com"}).status_code == 404
    assert published.get("/", headers={"Host": "localhost"}).status_code == 400


def test_other_websites_cannot_read_the_index_unless_listed() -> None:
    origin = {"Origin": "https://panel.example.com"}
    assert (
        "access-control-allow-origin" not in client().get("/api/v1/health", headers=origin).headers
    )

    listed = client(CORS_ALLOWED_ORIGINS="https://panel.example.com")
    allowed = listed.get("/api/v1/health", headers=origin).headers
    assert allowed["access-control-allow-origin"] == "https://panel.example.com"
    other = listed.get("/api/v1/health", headers={"Origin": "https://mala.example"}).headers
    assert "access-control-allow-origin" not in other


def test_every_response_carries_the_security_headers() -> None:
    api = client()
    for path in ("/api/v1/health", "/no-existe", "/openapi.json"):
        headers = api.get(path).headers
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
        assert headers["cache-control"] == "no-store"
    assert api.get("/api/v1/health", headers={"Host": "otro"}).headers["referrer-policy"]


def test_docs_load_one_exact_version_and_check_it() -> None:
    response = client().get("/docs")
    assert response.status_code == 200
    external = re.findall(
        r'(?:src|href)="(https://[^"]+)" integrity="(sha384-[^"]{64})"', response.text
    )
    assert [url.rsplit("/", 1)[-1] for url, _ in external] == [
        "swagger-ui.css",
        "swagger-ui-bundle.js",
    ]
    assert all(re.search(r"@\d+\.\d+\.\d+/", url) for url, _ in external)
    assert response.text.count("https://") == 2

    policy = response.headers["content-security-policy"]
    assert "'unsafe-inline'" not in policy.split("script-src")[1].split(";")[0]
    assert client().get("/redoc").status_code == 404


def test_long_requests_are_cut_off() -> None:
    use_case = AsyncMock()
    set_search_use_case(use_case)
    try:
        api = client()
        assert api.post("/api/v1/search", json={"query": "x" * 4001}).status_code == 422
        assert api.post("/api/v1/search", json={"query": "x" * 70_000}).status_code == 413
        assert not use_case.execute.called
    finally:
        set_search_use_case(None)


def test_webhook_accepts_larger_bodies_than_the_rest() -> None:
    validator = MagicMock()
    validator.verify_signature.return_value = False
    set_dependencies(validator=validator, queue=AsyncMock(), bronze=AsyncMock())
    try:
        api = client()
        assert api.post("/api/v1/webhook", content=b"x" * 1_000_000).status_code == 401
        validator.reset_mock()
        assert api.post("/api/v1/webhook", content=b"x" * (25 * 1024 * 1024 + 1)).status_code == 413
        assert not validator.verify_signature.called
    finally:
        set_dependencies()


async def test_only_a_few_searches_run_at_once() -> None:
    limiter = WorkLimiter(running=2, waiting=3)
    release = asyncio.Event()
    running = 0
    most = 0

    async def work() -> None:
        nonlocal running, most
        async with limiter.slot():
            running += 1
            most = max(most, running)
            await release.wait()
            running -= 1

    tasks = [asyncio.create_task(work()) for _ in range(5)]
    await asyncio.sleep(0)
    with pytest.raises(HTTPException) as refused:
        await work()
    assert refused.value.status_code == 503
    assert refused.value.headers == {"Retry-After": "5"}

    release.set()
    await asyncio.gather(*tasks)
    assert most == 2
    await work()  # Al vaciarse vuelve a dejar pasar


async def test_a_failed_search_gives_its_place_back() -> None:
    limiter = WorkLimiter(running=1, waiting=0)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            async with limiter.slot():
                raise RuntimeError
    async with limiter.slot():
        pass
