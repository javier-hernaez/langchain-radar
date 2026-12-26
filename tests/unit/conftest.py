import hashlib
import warnings
from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from src.infrastructure.vector.qdrant_adapter import QdrantVectorAdapter


class FakeEmbedder:
    """Vectores repetibles sin modelo: cada texto da siempre el mismo, y otro distinto si cambia `seed`."""

    def __init__(self, seed: str = "a", dimension: int = 4) -> None:
        self.seed = seed
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        digests = [hashlib.sha256((self.seed + t).encode()).digest() for t in texts]
        return [[byte / 255 + 0.01 for byte in d[: self._dimension]] for d in digests]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([len(t) % 97], [1.0]) for t in texts]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def qdrant() -> Iterator[QdrantClient]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        client = QdrantClient(":memory:")
        yield client
        client.close()


@pytest.fixture
def index(qdrant: QdrantClient) -> QdrantVectorAdapter:
    return QdrantVectorAdapter(client=qdrant, dimension=4)
