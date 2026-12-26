from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SymbolMatch(BaseModel):
    """Una clase, método o función localizada por su nombre."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_name: str
    entity_type: str
    canonical_import: str
    file_path: str
    start_line: int = 1
    last_updated: datetime
    pr_number: int | None = None
    is_deprecated: bool = False
    content: str
    members: tuple[str, ...] = Field(default=(), description="Métodos, si es una clase")


class SymbolResponse(BaseModel):
    """Resultado de buscar un símbolo por nombre exacto."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    matches: tuple[SymbolMatch, ...] = ()


class ChangeSummary(BaseModel):
    """Un PR fusionado, resumido a partir de los fragmentos de diff que se indexaron."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pr_number: int
    title: str
    author: str
    merged_at: datetime
    breaking_change: bool = Field(
        default=False, description="El PR o alguno de sus diffs menciona una rotura u obsolescencia"
    )
    files: tuple[str, ...] = ()


class ChangesResponse(BaseModel):
    """PR fusionados desde una fecha, del más reciente al más antiguo."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    since: datetime
    changes: tuple[ChangeSummary, ...] = ()
