# LangChain Radar

Buscador sobre el código y la documentación de LangChain que se mantiene al día solo. Cada vez que se
fusiona un PR en el repositorio de LangChain, un webhook avisa, se descargan los ficheros cambiados, se
trocean y se indexan. Así las búsquedas devuelven el código de hoy, no el de la fecha de corte de un
modelo.

## Cómo funciona

1. **Entrada.** `POST /api/v1/webhook` recibe el aviso de GitHub, comprueba la firma HMAC, descarta los
   repetidos (Redis, `SETNX` con 24 h de caducidad) y lo deja en una cola de Redis Streams. También
   hay un `backfill` que recorre los PR antiguos.
2. **Worker.** Lee la cola y se queda con los PR fusionados del repositorio configurado; los de cualquier
   otro los ignora. Pide a la API de GitHub los ficheros del PR tal como quedaron en el commit
   de merge y guarda el JSON original en MinIO. Los mensajes que se quedan a medias se recuperan con
   `XAUTOCLAIM`; los que fallan varias veces van a `<stream>_dlq`. De cada fichero solo se conserva la
   última versión, y lo que se borra o se renombra desaparece del índice; los diffs se guardan todos.
3. **Troceado.** El Python se parte por el árbol sintáctico: cada clase queda como un fragmento «padre»
   con su esqueleto y cada método como «hijo» enlazado a ella. Los `.mdx` de la documentación se parten
   por secciones y los diffs por bloques. Antes de indexar se quitan los secretos que encajen con las
   firmas de Gitleaks, y cada fichero se asocia a su import público
   (`from langchain_core.language_models import BaseChatModel`).
4. **Almacenamiento.** Los fragmentos limpios van a tablas Delta Lake y de ahí a Qdrant, con un vector
   denso (`bge-small-en-v1.5`) y otro disperso (BM25).
5. **Búsqueda.** `POST /api/v1/search` combina los dos vectores, reordena los resultados con
   `bge-reranker-base` y añade el contexto del fragmento padre. Todo corre en CPU con FastEmbed. Los
   diffs solo salen con `include_diffs`.

## Estructura

```text
config/           ajustes tipados, leídos de .env
docker/           MinIO, Qdrant, Redis y la imagen del worker
src/domain/       modelos y puertos (interfaces de almacenamiento, cola, vectores)
src/application/  casos de uso y troceadores
src/infrastructure/  adaptadores: MinIO, Delta, Qdrant, Redis, GitHub, FastEmbed
src/interfaces/   API (FastAPI), servidor MCP, CLI y cliente de Python
tests/            pruebas unitarias y evaluación de la búsqueda
```

## Puesta en marcha

Necesita Python 3.12 y Docker para los servicios.

```bash
uv sync --all-extras                                  # las versiones exactas de uv.lock
cp .env.example .env
for clave in SECRET_KEY GITHUB_WEBHOOK_SECRET REDIS_PASSWORD MINIO_ROOT_PASSWORD MINIO_SECRET_KEY QDRANT_API_KEY; do
  sed -i "s|^$clave=.*|$clave=$(openssl rand -hex 32)|" .env
done
docker compose -f docker/docker-compose.yml up -d     # Qdrant :6333, MinIO :9001, Redis :6379
```

No hay contraseñas por defecto: sin las de `.env`, el compose no arranca. En `GITHUB_TOKEN` va un token de
GitHub con permiso de solo lectura en repositorios públicos; hace falta para el `backfill`, y sin él el
worker se queda en las 60 peticiones por hora que GitHub deja hacer sin identificarse. Con
`APP_ENV=production` la aplicación no arranca si `SECRET_KEY` o `GITHUB_WEBHOOK_SECRET` tienen menos de 32
caracteres.

```bash
uv run python -m src.interfaces.cli.manage serve --port 8000   # API, documentación en /docs
uv run python -m src.interfaces.cli.manage worker              # procesa la cola
uv run python -m src.interfaces.cli.manage backfill --max-prs 50
uv run python -m src.interfaces.cli.manage reindex             # recalcula los vectores
uv run python -m src.interfaces.cli.manage mcp                 # servidor MCP
uv run python -m src.interfaces.cli.manage status              # sincronización y puntos de control
uv run python -m src.interfaces.cli.manage eval                # Recall@5, MRR y NDCG
```

## API

| Método | Ruta | Qué hace |
| --- | --- | --- |
| `POST` | `/api/v1/search` | Búsqueda híbrida con reordenación y contexto del padre |
| `GET` | `/api/v1/symbols/{nombre}` | Definición de una clase, método o función por su nombre |
| `GET` | `/api/v1/changes` | PR de los últimos días; filtros `days`, `since`, `module` y `breaking_only` |
| `POST` | `/api/v1/webhook` | Recibe los avisos de GitHub |
| `GET` | `/api/v1/health` | Dice si contestan la API, Qdrant y Redis |
| `GET` | `/api/v1/status/sync` | Última sincronización, colección activa y avance de la reindexación |
| `POST` | `/api/v1/admin/reindex` | Reindexa en segundo plano sin cortar el servicio |
| `GET` | `/metrics` | Métricas de Prometheus |

Desde Python:

```python
from src.interfaces.client import RadarClient

with RadarClient(base_url="http://localhost:8000") as client:
    for hit in client.search("how to bind tools to chat model", limit=5).results:
        print(f"{hit.rerank_score:.3f} {hit.canonical_import}")
    for change in client.get_changes(days=7, breaking_only=True).changes:
        print(f"#{change.pr_number} {change.title}")
```

También hay `AsyncRadarClient` con los mismos métodos.

## Usarlo desde un asistente de programación

El servidor MCP da a cualquier asistente que hable ese protocolo cuatro herramientas: `search_langchain`
(buscar por lo que hace el código), `get_symbol` (la definición actual de una clase, método o función),
`recent_changes` (qué ha cambiado y qué rompe) e `index_status`. Es un cliente de la API, así que necesita
que esté en marcha, pero no carga modelos y puede correr en otro equipo:

```json
{
  "mcpServers": {
    "langchain-radar": {
      "command": "uv",
      "args": ["run", "--directory", "/ruta/a/langchain-radar", "python", "-m", "src.interfaces.mcp.server"],
      "env": { "RADAR_API_URL": "http://localhost:8000" }
    }
  }
}
```

Con `manage mcp --http 8765` se sirve en `http://127.0.0.1:8765/mcp`, solo para el propio equipo.

## Seguridad

La API y los almacenes solo escuchan en el propio equipo, y la API solo contesta si la piden por uno de los
nombres de `ALLOWED_HOSTS`. Así, ninguna web abierta en el navegador puede leer el índice, que importa si lo
que se indexa es un repositorio privado. Las webs que sí deban usarla van en `CORS_ALLOWED_ORIGINS`.

Para recibir los avisos de GitHub, algo tiene que ser público. Con un proxy con HTTPS delante, publica **solo**
`/api/v1/webhook`, que comprueba la firma, y añade el dominio a `ALLOWED_HOSTS`. Las búsquedas y las métricas no
piden contraseña, y cada búsqueda gasta CPU: por eso no se hacen más de dos a la vez, con ocho esperando.

- **Webhook.** Se rechaza todo lo que no venga firmado con `GITHUB_WEBHOOK_SECRET`; sin secreto, se rechaza
  todo. Un aviso repetido o que llega tarde no devuelve el índice a una versión anterior.
- **Administración.** `/api/v1/admin` pide `SECRET_KEY` y está apagada si no se ha definido.
- **Contenedores.** Sin root, sin privilegios y con el disco de solo lectura. Solo salen a Internet la API y el
  worker, y la aplicación entra en MinIO con un usuario que no puede administrarlo.
- **Dependencias.** Fijadas con su huella en `uv.lock`, y nunca publicadas hace menos de una semana. El CI
  busca secretos en todo el historial, analiza el código y revisa la imagen.

## Reindexar

Hace falta al cambiar de modelo de embeddings. `manage reindex` lee los fragmentos que ya están en Qdrant,
calcula sus vectores con el modelo configurado en una colección nueva y, cuando está completa, apunta a
ella el alias. Mientras tanto se sigue buscando en la anterior, y lo que indexe el worker a mitad también
se copia. Si algo falla, el alias no se toca. Con `--no-swap` la colección nueva se queda preparada sin
ponerse en servicio.

Al cambiar de modelo hay que reiniciar la API y el worker con la misma configuración, porque las consultas
se calculan con el suyo. La colección anterior se conserva para poder volver atrás; bórrala cuando no la
necesites. La primera vez no queda ninguna, porque Qdrant no deja que un alias se llame igual que una
colección.

## Pruebas

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=src
```

Las pruebas usan clientes en memoria, así que no necesitan Docker.
