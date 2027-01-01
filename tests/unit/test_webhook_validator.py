import hashlib
import hmac

from src.infrastructure.github.webhook_validator import WebhookValidator


def test_webhook_validator_valid_signature() -> None:
    secret = "super_secret_webhook_key"
    validator = WebhookValidator(secret=secret)

    payload_bytes = b'{"action": "closed", "number": 42}'
    signature = "sha256=" + hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()

    assert validator.verify_signature(payload_bytes, signature) is True


def test_webhook_validator_invalid_signature() -> None:
    secret = "super_secret_webhook_key"
    validator = WebhookValidator(secret=secret)

    payload_bytes = b'{"action": "closed"}'
    invalid_signature = "sha256=invalidhex0000000000000000000000000000000000000000000000000000"

    assert validator.verify_signature(payload_bytes, invalid_signature) is False


def test_webhook_validator_missing_signature_prefix() -> None:
    secret = "secret"
    validator = WebhookValidator(secret=secret)

    assert validator.verify_signature(b"{}", None) is False
    assert validator.verify_signature(b"{}", "nosha256prefix") is False


def test_webhook_validator_rejects_everything_without_a_secret() -> None:
    validator = WebhookValidator(secret="")
    with_empty_key = "sha256=" + hmac.new(b"", b"{}", hashlib.sha256).hexdigest()
    assert validator.verify_signature(b"{}", None) is False
    assert validator.verify_signature(b"{}", with_empty_key) is False


def test_webhook_validator_survives_a_signature_that_is_not_ascii() -> None:
    assert WebhookValidator(secret="s").verify_signature(b"{}", "sha256=ñ") is False
