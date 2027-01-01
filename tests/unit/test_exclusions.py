from src.infrastructure.github.exclusions import is_excluded_file


def test_exclusion_rules() -> None:
    # Lockfiles deben ser excluidos
    assert is_excluded_file("poetry.lock") is True
    assert is_excluded_file("subfolder/uv.lock") is True
    assert is_excluded_file("package-lock.json") is True

    # Binarios y assets estáticos minificados
    assert is_excluded_file("static/bundle.min.js") is True
    assert is_excluded_file("assets/logo.png") is True
    assert is_excluded_file("compiled/lib.so") is True
    assert is_excluded_file("data/dump.parquet") is True

    # Test fixtures
    assert is_excluded_file("tests/fixtures/sample_payload.json") is True

    # Archivos válidos de código y documentación
    assert is_excluded_file("libs/core/langchain_core/tools.py") is False
    assert is_excluded_file("docs/guides/quickstart.md") is False
    assert is_excluded_file("docs/tutorial.mdx") is False
