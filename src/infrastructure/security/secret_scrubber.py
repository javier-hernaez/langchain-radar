import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Expresiones regulares basadas en especificaciones oficiales de Gitleaks. Sin longitud máxima: con ella, de
# una clave más larga de lo previsto se quedaría en el texto el final, o entera
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "openai_api_key": re.compile(
        r"\bsk-(?:(?:proj|svcacct|admin)-[a-zA-Z0-9_-]{20,}|[a-zA-Z0-9]{20,})"
    ),
    "anthropic_api_key": re.compile(r"\bsk-ant-[a-zA-Z0-9_-]{20,}"),
    "langsmith_api_key": re.compile(r"\blsv2_(?:pt|sk)_[a-zA-Z0-9_]{20,}"),
    "huggingface_token": re.compile(r"\bhf_[a-zA-Z0-9]{30,}"),
    "google_api_key": re.compile(r"\bAIza[a-zA-Z0-9_-]{35}"),
    "github_pat": re.compile(r"\b(?:gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{40,})"),
    "gitlab_pat": re.compile(r"\bglpat-[a-zA-Z0-9_.-]{20,}"),
    "pypi_token": re.compile(r"\bpypi-[a-zA-Z0-9_-]{50,}"),
    "npm_token": re.compile(r"\bnpm_[a-zA-Z0-9]{36,}"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    "stripe_key": re.compile(r"\b[rs]k_live_[a-zA-Z0-9]{20,}"),
    "jwt_token": re.compile(r"\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}"),
    # Hasta el final si el texto se corta antes, como en un diff
    "pem_private_key": re.compile(
        r"-----BEGIN (?:[A-Z]+ ){0,3}PRIVATE KEY(?: BLOCK)?-----[\s\S]{0,8000}?"
        r"(?:-----END (?:[A-Z]+ ){0,3}PRIVATE KEY(?: BLOCK)?-----|\Z)"
    ),
    "slack_token": re.compile(r"\bx(?:ox[abeoprs]|app)-[a-zA-Z0-9-]{10,}"),
    "slack_webhook": re.compile(
        r"https://hooks\.slack\.com/(?:services|workflows|triggers)/[a-zA-Z0-9/_-]{20,}"
    ),
}


@dataclass(frozen=True)
class ScrubResult:
    """Resultado del proceso de sanitización de secretos."""

    sanitized_text: str
    secrets_found: tuple[str, ...]
    has_secrets: bool


class SecretScrubber:
    """Interceptor de seguridad pre-ingesta para detectar y enmascarar credenciales sensibles."""

    REDACTION_TOKEN = "[REDACTED_SECRET]"

    def __init__(self, patterns: dict[str, re.Pattern[str]] | None = None) -> None:
        self._patterns = patterns or SECRET_PATTERNS

    def scrub(self, text: str) -> ScrubResult:
        """Sanitiza el texto reemplazando cualquier secreto detectado por [REDACTED_SECRET]."""
        if not text:
            return ScrubResult(sanitized_text="", secrets_found=(), has_secrets=False)

        detected_types: list[str] = []
        clean_text = text

        for secret_name, pattern in self._patterns.items():
            matches = pattern.findall(clean_text)
            if matches:
                detected_types.append(secret_name)
                # Solo el tipo y cuántas hay, nunca la clave
                # nosemgrep: python-logger-credential-disclosure
                logger.warning(
                    "Secreto detectado y sanitizado pre-ingesta: tipo=%s, coincidencias=%d",
                    secret_name,
                    len(matches),
                )
                clean_text = pattern.sub(self.REDACTION_TOKEN, clean_text)

        return ScrubResult(
            sanitized_text=clean_text,
            secrets_found=tuple(detected_types),
            has_secrets=len(detected_types) > 0,
        )
