import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from src.domain.models.search import SearchResponse, SearchResultItem, SearchTimings
from tests.evaluation.run_rag_eval import (
    EvaluationError,
    evaluate_syntactic_validity,
    run_evaluation,
)


def test_evaluate_syntactic_validity() -> None:
    valid_import = "from langchain_core.language_models import BaseChatModel"
    assert evaluate_syntactic_validity(valid_import) is True

    invalid_import = "from langchain_core.language_models import ("
    assert evaluate_syntactic_validity(invalid_import) is False


def test_golden_dataset_structure() -> None:
    dataset_path = Path("tests/evaluation/golden_dataset.json")
    assert dataset_path.exists()

    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    assert isinstance(data, list)
    assert len(data) >= 10
    for item in data:
        assert "question" in item
        assert "expected_symbol" in item
        assert "expected_canonical_import" in item
        assert evaluate_syntactic_validity(item["expected_canonical_import"]) is True


def _response(*items: SearchResultItem) -> SearchResponse:
    return SearchResponse(
        query="q",
        took_ms=1.0,
        timings=SearchTimings(hybrid_retrieval_ms=1.0),
        total_hits=len(items),
        results=items,
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    cases = [
        {
            "id": f"eval_{n}",
            "question": "¿Dónde está RunnablePassthrough?",
            "expected_symbol": "RunnablePassthrough",
            "expected_canonical_import": "from langchain_core.runnables import RunnablePassthrough",
        }
        for n in range(2)
    ]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


@pytest.fixture
def search() -> Iterator[AsyncMock]:
    """Sustituye Qdrant, los modelos y el caso de uso; devuelve el execute simulado."""
    module = "tests.evaluation.run_rag_eval"
    with (
        patch(f"{module}.QdrantVectorAdapter"),
        patch(f"{module}.FastembedEmbeddingAdapter"),
        patch(f"{module}.FastembedRerankerAdapter"),
        patch(f"{module}.SearchCodeUseCase") as use_case_cls,
    ):
        execute = AsyncMock()
        use_case_cls.return_value = MagicMock(execute=execute)
        yield execute


async def test_run_evaluation_fails_when_searches_fail(dataset: Path, search: AsyncMock) -> None:
    search.side_effect = ConnectionError("connection refused")

    with pytest.raises(EvaluationError, match="Fallaron 2 de 2"):
        await run_evaluation(dataset)


async def test_run_evaluation_fails_when_index_is_empty(dataset: Path, search: AsyncMock) -> None:
    search.return_value = _response()

    with pytest.raises(EvaluationError, match="índice está vacío"):
        await run_evaluation(dataset)


async def test_run_evaluation_reports_metrics(dataset: Path, search: AsyncMock) -> None:
    hit = SearchResultItem(
        chunk_id=uuid4(),
        hybrid_score=0.9,
        entity_name="RunnablePassthrough",
        canonical_import="from langchain_core.runnables import RunnablePassthrough",
        file_path="libs/core/langchain_core/runnables/passthrough.py",
        release_version="1.0.0",
        last_updated=datetime.now(UTC),
        content="class RunnablePassthrough: ...",
    )
    search.side_effect = [_response(hit), _response()]

    report = await run_evaluation(dataset)

    assert report["total_cases"] == 2
    assert report["hit_rate_at_5"] == 0.5
    assert report["mean_reciprocal_rank"] == 0.5
