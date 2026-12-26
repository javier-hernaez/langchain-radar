import urllib.parse
from datetime import datetime
from typing import Any, Literal

import httpx

from src.domain.models.catalog import ChangesResponse, SymbolResponse
from src.domain.models.search import SearchFilters, SearchQuery, SearchResponse


def _changes_params(
    days: int, since: datetime | None, module: str | None, breaking_only: bool, limit: int
) -> dict[str, str | int | bool]:
    params: dict[str, str | int | bool] = {
        "days": days,
        "breaking_only": breaking_only,
        "limit": limit,
    }
    if since is not None:
        params["since"] = since.isoformat()
    if module:
        params["module"] = module
    return params


class AsyncRadarClient:
    """Cliente asíncrono para interactuar con la API REST de LangChain Radar."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 10.0,
        admin_token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.admin_token = admin_token
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "AsyncRadarClient":
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Cierra el cliente HTTP si está abierto."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def search(
        self,
        query: str,
        limit: int = 5,
        filters: SearchFilters | None = None,
        search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
        use_reranker: bool = True,
        include_parent_context: bool = True,
        include_diffs: bool = False,
    ) -> SearchResponse:
        """Ejecuta una búsqueda semántica híbrida con re-ranking."""
        payload = SearchQuery(
            query=query,
            limit=limit,
            filters=filters or SearchFilters(),
            search_mode=search_mode,
            use_reranker=use_reranker,
            include_parent_context=include_parent_context,
            include_diffs=include_diffs,
        ).model_dump(mode="json")

        client = self._get_client()
        resp = await client.post("/api/v1/search", json=payload)
        resp.raise_for_status()
        return SearchResponse.model_validate(resp.json())

    async def get_symbol(self, name: str, limit: int = 5) -> SymbolResponse:
        """Localiza una clase, método o función por su nombre exacto."""
        client = self._get_client()
        resp = await client.get(
            f"/api/v1/symbols/{urllib.parse.quote(name, safe='')}", params={"limit": limit}
        )
        resp.raise_for_status()
        return SymbolResponse.model_validate(resp.json())

    async def get_changes(
        self,
        days: int = 14,
        since: datetime | None = None,
        module: str | None = None,
        breaking_only: bool = False,
        limit: int = 20,
    ) -> ChangesResponse:
        """Lista los PR fusionados desde una fecha, del más reciente al más antiguo."""
        client = self._get_client()
        resp = await client.get(
            "/api/v1/changes", params=_changes_params(days, since, module, breaking_only, limit)
        )
        resp.raise_for_status()
        return ChangesResponse.model_validate(resp.json())

    async def get_health(self) -> dict[str, Any]:
        """Consulta el estado de salud de la API y sus componentes."""
        client = self._get_client()
        resp = await client.get("/api/v1/health")
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]

    async def get_sync_status(self) -> dict[str, Any]:
        """Consulta el estado de sincronización y colección activa."""
        client = self._get_client()
        resp = await client.get("/api/v1/status/sync")
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]

    async def trigger_reindex(
        self, version_tag: str, admin_token: str | None = None
    ) -> dict[str, Any]:
        """Lanza una reindexación; el avance se consulta con `get_sync_status`."""
        token = admin_token or self.admin_token
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        client = self._get_client()
        resp = await client.post(
            "/api/v1/admin/reindex",
            json={"new_version_tag": version_tag},
            headers=headers,
        )
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]


class RadarClient:
    """Cliente síncrono para interactuar con la API REST de LangChain Radar."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 10.0,
        admin_token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.admin_token = admin_token
        self._client: httpx.Client | None = None

    def __enter__(self) -> "RadarClient":
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if self._client:
            self._client.close()
            self._client = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self._client

    def close(self) -> None:
        """Cierra el cliente HTTP si está abierto."""
        if self._client:
            self._client.close()
            self._client = None

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: SearchFilters | None = None,
        search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
        use_reranker: bool = True,
        include_parent_context: bool = True,
        include_diffs: bool = False,
    ) -> SearchResponse:
        """Ejecuta una búsqueda semántica híbrida con re-ranking de forma síncrona."""
        payload = SearchQuery(
            query=query,
            limit=limit,
            filters=filters or SearchFilters(),
            search_mode=search_mode,
            use_reranker=use_reranker,
            include_parent_context=include_parent_context,
            include_diffs=include_diffs,
        ).model_dump(mode="json")

        client = self._get_client()
        resp = client.post("/api/v1/search", json=payload)
        resp.raise_for_status()
        return SearchResponse.model_validate(resp.json())

    def get_symbol(self, name: str, limit: int = 5) -> SymbolResponse:
        """Localiza una clase, método o función por su nombre exacto."""
        client = self._get_client()
        resp = client.get(
            f"/api/v1/symbols/{urllib.parse.quote(name, safe='')}", params={"limit": limit}
        )
        resp.raise_for_status()
        return SymbolResponse.model_validate(resp.json())

    def get_changes(
        self,
        days: int = 14,
        since: datetime | None = None,
        module: str | None = None,
        breaking_only: bool = False,
        limit: int = 20,
    ) -> ChangesResponse:
        """Lista los PR fusionados desde una fecha, del más reciente al más antiguo."""
        client = self._get_client()
        resp = client.get(
            "/api/v1/changes", params=_changes_params(days, since, module, breaking_only, limit)
        )
        resp.raise_for_status()
        return ChangesResponse.model_validate(resp.json())

    def get_health(self) -> dict[str, Any]:
        """Consulta el estado de salud de la API."""
        client = self._get_client()
        resp = client.get("/api/v1/health")
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]

    def get_sync_status(self) -> dict[str, Any]:
        """Consulta el estado de sincronización y colección activa."""
        client = self._get_client()
        resp = client.get("/api/v1/status/sync")
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]

    def trigger_reindex(self, version_tag: str, admin_token: str | None = None) -> dict[str, Any]:
        """Lanza una reindexación; el avance se consulta con `get_sync_status`."""
        token = admin_token or self.admin_token
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        client = self._get_client()
        resp = client.post(
            "/api/v1/admin/reindex",
            json={"new_version_tag": version_tag},
            headers=headers,
        )
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]
