from src.evaluation.evaluator import _safe_error_message


def test_safe_error_message_includes_cause_and_redacts_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-secret")
    try:
        try:
            raise OSError("socket closed")
        except OSError as cause:
            raise ConnectionError("Groq request failed with test-groq-secret") from cause
    except ConnectionError as error:
        message = _safe_error_message(error)

    assert "ConnectionError: Groq request failed with [REDACTED]" in message
    assert "OSError: socket closed" in message
    assert "test-groq-secret" not in message
