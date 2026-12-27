from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Claves de ejemplo que han estado en este repositorio: las conoce cualquiera
_EXAMPLE_SECRETS = frozenset(
    {"dev-secret-key-change-in-production", "your_webhook_hmac_secret_here"}
)
_MIN_SECRET_LENGTH = 32


def _split_commas(value: object) -> object:
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    return value


CommaSeparated = Annotated[tuple[str, ...], NoDecode, BeforeValidator(_split_commas)]


class Settings(BaseSettings):
    """Configuración centralizada y tipada de la aplicación."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Entorno
    app_env: Literal["development", "testing", "production"] = Field(
        default="development", alias="APP_ENV"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", alias="LOG_LEVEL"
    )

    # Servidor FastAPI
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT", ge=1024, le=65535)
    # Clave de la administración. Sin ella, la administración está apagada
    secret_key: str = Field(default="", alias="SECRET_KEY")
    # Nombres por los que se puede pedir la API. Con cualquier otro se rechaza: si no, una página web podría
    # apuntar su dominio a este equipo y leer el índice desde el navegador de quien la visita
    allowed_hosts: CommaSeparated = Field(
        default=("localhost", "127.0.0.1", "[::1]"), alias="ALLOWED_HOSTS"
    )
    # Webs que pueden usar la API desde el navegador, con su origen completo (https://panel.example.com)
    cors_allowed_origins: CommaSeparated = Field(default=(), alias="CORS_ALLOWED_ORIGINS")

    # Dirección de la API para los clientes que se conectan a ella (servidor MCP)
    radar_api_url: str = Field(default="http://localhost:8000", alias="RADAR_API_URL")

    # Ingesta GitHub
    github_token: str = Field(default="", alias="GITHUB_TOKEN")
    # Secreto con el que GitHub firma sus avisos. Sin él se rechazan todos
    github_webhook_secret: str = Field(default="", alias="GITHUB_WEBHOOK_SECRET")
    github_repo_owner: str = Field(
        default="langchain-ai", alias="GITHUB_REPO_OWNER", pattern=r"^[A-Za-z0-9-]+$"
    )
    github_repo_name: str = Field(
        default="langchain", alias="GITHUB_REPO_NAME", pattern=r"^[A-Za-z0-9._-]+$"
    )

    # Redis (Deduplicación & Streams)
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT", ge=1, le=65535)
    redis_db: int = Field(default=0, alias="REDIS_DB", ge=0, le=15)
    redis_password: str | None = Field(default=None, alias="REDIS_PASSWORD")
    redis_stream_key: str = Field(default="stream:github_events", alias="REDIS_STREAM_KEY")
    redis_consumer_group: str = Field(default="radar_workers", alias="REDIS_CONSUMER_GROUP")
    redis_dedup_ttl_seconds: int = Field(default=86400, alias="REDIS_DEDUP_TTL_SECONDS", gt=0)

    # MinIO Lakehouse (Bronze & Silver)
    minio_endpoint: str = Field(default="localhost:9000", alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="", alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="", alias="MINIO_SECRET_KEY")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")
    minio_bronze_bucket: str = Field(default="bronze", alias="MINIO_BRONZE_BUCKET")
    minio_silver_bucket: str = Field(default="silver", alias="MINIO_SILVER_BUCKET")

    # Qdrant Vector DB (Gold)
    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT", ge=1, le=65535)
    qdrant_grpc_port: int = Field(default=6334, alias="QDRANT_GRPC_PORT", ge=1, le=65535)
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    # Sin definir, se usa HTTPS si hay clave
    qdrant_https: bool | None = Field(default=None, alias="QDRANT_HTTPS")
    qdrant_collection_active: str = Field(
        default="langchain_radar_active", alias="QDRANT_COLLECTION_ACTIVE"
    )
    qdrant_collection_prefix: str = Field(
        default="langchain_radar", alias="QDRANT_COLLECTION_PREFIX"
    )

    # Embeddings y Reranker (modelos soportados por FastEmbed / ONNX)
    embedding_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL_NAME"
    )
    sparse_model_name: str = Field(default="Qdrant/bm25", alias="SPARSE_MODEL_NAME")
    reranker_model_name: str = Field(default="BAAI/bge-reranker-base", alias="RERANKER_MODEL_NAME")
    embedding_batch_size: int = Field(default=64, alias="EMBEDDING_BATCH_SIZE", gt=0, le=512)
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")

    @field_validator("secret_key", "github_webhook_secret")
    @classmethod
    def _discard_example_secrets(cls, value: str) -> str:
        """Una clave de ejemplo no protege nada: cuenta como si no se hubiera definido."""
        return "" if value in _EXAMPLE_SECRETS else value

    @model_validator(mode="after")
    def _check_production_secrets(self) -> "Settings":
        """Impide arrancar en producción con secretos cortos o sin definir."""
        if self.app_env != "production":
            return self
        secrets = {
            "SECRET_KEY": self.secret_key,
            "GITHUB_WEBHOOK_SECRET": self.github_webhook_secret,
        }
        weak = [name for name, value in secrets.items() if len(value) < _MIN_SECRET_LENGTH]
        if weak:
            raise ValueError(
                f"Configuración insegura para producción: {' y '.join(weak)} "
                f"debe tener al menos {_MIN_SECRET_LENGTH} caracteres"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Devuelve una instancia cacheada singleton de la configuración."""
    return Settings()
