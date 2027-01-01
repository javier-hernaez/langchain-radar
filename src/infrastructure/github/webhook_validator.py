import hashlib
import hmac
import logging

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class WebhookValidator:
    """Validador criptográfico de firmas HMAC-SHA256 para GitHub Webhooks."""

    def __init__(self, secret: str | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._secret = secret if secret is not None else self._settings.github_webhook_secret

    def verify_signature(self, payload_bytes: bytes, signature_header: str | None) -> bool:
        """Verifica la firma de X-Hub-Signature-256. Sin secreto configurado no hay firma que valga."""
        if not self._secret:
            logger.warning("Aviso rechazado: falta definir GITHUB_WEBHOOK_SECRET")
            return False

        if not signature_header or not signature_header.startswith("sha256="):
            return False

        mac = hmac.new(self._secret.encode("utf-8"), msg=payload_bytes, digestmod=hashlib.sha256)
        # En bytes: con texto, compare_digest falla si la cabecera trae algo que no sea ASCII
        return hmac.compare_digest(
            mac.hexdigest().encode("ascii"), signature_header[7:].encode("utf-8")
        )
