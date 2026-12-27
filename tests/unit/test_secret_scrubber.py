import pytest

from src.infrastructure.security.secret_scrubber import SecretScrubber


def test_secret_scrubber_detects_openai_and_github_tokens() -> None:
    scrubber = SecretScrubber()
    dirty_text = (
        'OPENAI_API_KEY = "sk-proj-1234567890abcdef1234567890abcdef12345678"\n'
        'GITHUB_TOKEN = "ghp_1234567890abcdef1234567890abcdef12"\n'
        "print('safe string')\n"
    )

    res = scrubber.scrub(dirty_text)
    assert res.has_secrets is True
    assert "openai_api_key" in res.secrets_found
    assert "github_pat" in res.secrets_found
    assert "sk-proj-" not in res.sanitized_text
    assert "ghp_" not in res.sanitized_text
    assert SecretScrubber.REDACTION_TOKEN in res.sanitized_text
    assert "print('safe string')" in res.sanitized_text


def test_secret_scrubber_detects_aws_and_pem_keys() -> None:
    scrubber = SecretScrubber()
    dirty_text = (
        "AWS_KEY = 'AKIA1234567890ABCDEF'\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0...\n-----END RSA PRIVATE KEY-----\n"
    )

    res = scrubber.scrub(dirty_text)
    assert res.has_secrets is True
    assert "aws_access_key" in res.secrets_found
    assert "pem_private_key" in res.secrets_found
    assert "AKIA" not in res.sanitized_text
    assert "-----BEGIN" not in res.sanitized_text


def test_secret_scrubber_clean_text() -> None:
    scrubber = SecretScrubber()
    clean_text = "def hello_world(): return 'clean code without keys'"

    res = scrubber.scrub(clean_text)
    assert res.has_secrets is False
    assert res.secrets_found == ()
    assert res.sanitized_text == clean_text


# Con la forma y la longitud de las de verdad, montadas a trozos para que nadie las confunda con una
@pytest.mark.parametrize(
    ("kind", "secret"),
    [
        ("openai_api_key", "sk-" + "proj-" + "aB3_-" * 31 + "x"),
        ("openai_api_key", "sk-" + "svcacct-" + "aB3_-" * 31 + "x"),
        ("anthropic_api_key", "sk-" + "ant-api03-" + "aB3_-" * 19 + "AA"),
        ("langsmith_api_key", "lsv2" + "_pt_" + "0a" * 16 + "_" + "0a" * 5),
        ("huggingface_token", "hf" + "_" + "aB" * 17),
        ("google_api_key", "AI" + "za" + "aB3_-" * 7),
        ("github_pat", "gh" + "s_" + "aB3" * 12),
        ("github_pat", "github" + "_pat_" + "aB" * 11 + "_" + "aB3" * 19 + "ab"),
        ("gitlab_pat", "gl" + "pat-" + "aB3-_" * 4),
        ("pypi_token", "pypi" + "-AgEIcHlwaS5vcmc" + "aB3_-" * 30),
        ("npm_token", "npm" + "_" + "aB3" * 12),
        ("aws_access_key", "AS" + "IA" + "ABCD2345" * 2),
        ("stripe_key", "sk" + "_live_" + "aB3" * 12),
        ("slack_token", "xo" + "xb-123456789012-1234567890123-" + "aB3" * 8),
        ("slack_webhook", "https://hooks.slack.com/" + "services/T012345/B012345/" + "aB3" * 8),
    ],
)
def test_secret_scrubber_removes_whole_keys(kind: str, secret: str) -> None:
    res = SecretScrubber().scrub(f'KEY = "{secret}"  # no')
    assert res.sanitized_text == f'KEY = "{SecretScrubber.REDACTION_TOKEN}"  # no'
    assert res.secrets_found == (kind,)


def test_secret_scrubber_removes_a_private_key_cut_by_a_diff() -> None:
    patch = (
        "@@ -0,0 +1,3 @@\n+-----BEGIN " + "ENCRYPTED PRIVATE KEY-----\n+MIIFHDBOBgkq\n+hkiG9w0BBQ0w"
    )
    res = SecretScrubber().scrub(patch)
    assert res.sanitized_text == f"@@ -0,0 +1,3 @@\n+{SecretScrubber.REDACTION_TOKEN}"


def test_secret_scrubber_keeps_code_that_only_resembles_a_key() -> None:
    code = "sk-learn, task-scheduler-for-long-running-jobs, hf_hub_download(repo_id), npm_install()"
    assert not SecretScrubber().scrub(code).has_secrets
