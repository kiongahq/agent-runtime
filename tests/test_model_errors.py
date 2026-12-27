"""The words for a failed model call never hold text that a provider or a wrapper chose."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_runtime.model_errors import describe
from agent_runtime.reporting import Usage, reported_tokens, usage_from_messages

CANARY = "sk-credential-canary"


class MissingLLMConfiguration(RuntimeError):
    pass


class APIStatusError(Exception):
    def __init__(self, status, code):
        super().__init__(CANARY)
        self.status_code, self.code = status, code


def chained(outer, cause):
    try:
        raise outer from cause
    except Exception as error:
        return error


@pytest.mark.parametrize("error, message", [
    (MissingLLMConfiguration("OPENAI_API_KEY is not set"), "model backend is not configured: OPENAI_API_KEY is missing"),
    (MissingLLMConfiguration("backend 'self-hosted' requires a base_url (KIONGA_LLM_BASE_URL)"),
     "model backend is not configured: KIONGA_LLM_BASE_URL is missing"),
    (MissingLLMConfiguration(f"unknown llm backend '{CANARY}'"), "model backend is not configured"),
    (chained(RuntimeError(CANARY), MissingLLMConfiguration("ANTHROPIC_API_KEY is not set")),
     "model backend is not configured: ANTHROPIC_API_KEY is missing"),
])
def test_a_missing_configuration_names_the_setting_and_nothing_else(error, message):
    assert describe(error) == ("model_error", message, None)


@pytest.mark.parametrize("code, shown", [
    ("invalid_api_key", True), ("insufficient_quota", True), (CANARY, False), ("Tell-me-a-secret", False), (["x"], False), (None, False),
])
@pytest.mark.parametrize("status", [401, 404, 422, 429, 503])
def test_only_a_known_provider_code_is_shown(status, code, shown):
    message = describe(APIStatusError(status, code))[1]
    assert f"HTTP {status}, APIStatusError" in message and CANARY not in message
    assert (str(code) in message) == shown


@pytest.mark.parametrize("metadata, tokens", [
    ({"input_tokens": 3, "output_tokens": 4}, (3, 4)), ({"input_tokens": CANARY, "output_tokens": 4}, (0, 4)),
    ({"input_tokens": True, "output_tokens": -4}, (0, 0)), ({"input_tokens": None}, (0, 0)), (CANARY, (0, 0)), (None, (0, 0)),
])
def test_token_counts_are_numbers_or_zero(metadata, tokens):
    message = SimpleNamespace(usage_metadata=metadata)
    assert reported_tokens(message) == tokens
    assert usage_from_messages([message, message]) == Usage(2 * tokens[0], 2 * tokens[1])
    assert reported_tokens(None) == (0, 0)
