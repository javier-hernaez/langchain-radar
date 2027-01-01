from pathlib import PurePosixPath

# Ficheros que no aportan nada a la búsqueda
EXCLUDED_EXTENSIONS: set[str] = {
    ".lock",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".svg",
    ".min.js",
    ".min.css",
    ".map",
    ".wasm",
    ".so",
    ".dll",
    ".dylib",
    ".exe",
    ".bin",
    ".pyc",
    ".parquet",
}

EXCLUDED_FILENAMES: set[str] = {
    "poetry.lock",
    "uv.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Pipfile.lock",
}

EXCLUDED_DIR_PATTERNS: tuple[str, ...] = (
    "tests/fixtures/",
    "tests/data/",
    "node_modules/",
    ".git/",
    "dist/",
    "build/",
)


def is_excluded_file(file_path: str) -> bool:
    """Indica si un fichero no se indexa: dependencias fijadas, binarios, minificados y carpetas generadas."""
    norm_path = PurePosixPath(file_path.replace("\\", "/"))
    filename = norm_path.name.lower()

    if filename in EXCLUDED_FILENAMES:
        return True

    if (
        any(filename.endswith(ext) for ext in EXCLUDED_EXTENSIONS)
        or norm_path.suffix.lower() in EXCLUDED_EXTENSIONS
    ):
        return True

    path_str = str(norm_path).lower()
    return any(excluded_dir.lower() in path_str for excluded_dir in EXCLUDED_DIR_PATTERNS)
