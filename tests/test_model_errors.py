"""The words for a failed model call never hold text that a provider or a wrapper chose."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_runtime.agent_turns import PLATFORM_MODEL, AgentTurnRequest, TurnError, run_turn
from agent_runtime.model_errors import describe
from agent_runtime.native_graph.judge import JudgeError, judge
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


class Hostile:
    """A reply whose attributes raise an error with the provider's text."""

    def __init__(self, broken, **fine):
        self.broken, self.fine = broken, fine

    def __getattr__(self, name):
        if name in ("broken", "fine"):
            raise AttributeError(name)
        if name == self.broken:
            raise ValueError(CANARY)
        if name in self.fine:
            return self.fine[name]
        raise AttributeError(name)


class Model:
    def __init__(self, reply):
        self.reply = reply

    def bind(self, **_):
        return self

    async def ainvoke(self, _):
        return self.reply


class HostileCounts(dict):
    """Token counts whose entries raise an error with the provider's text."""

    def get(self, *_):
        raise ValueError(CANARY)

    __getitem__ = get


VERDICT = '{"safety": {"score": 1, "reason": "fine"}}'
TURN = {"run_id": "atr-" + "a" * 24, "worker_id": "atw-" + "a" * 24, "turn": 1, "model": PLATFORM_MODEL, "system": "s",
        "messages": [{"role": "user", "content": "hi"}], "tools": [], "max_output_tokens": 10}


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    Hostile("usage_metadata", content=VERDICT), SimpleNamespace(content=VERDICT, usage_metadata=HostileCounts(input_tokens=1)),
])
async def test_token_counts_that_cannot_be_read_cost_nothing(reply):
    assert reported_tokens(reply) == (0, 0)
    assert (await judge(Model(reply), criteria=["safety"], request="q", reply="a"))["scores"]["safety"]["score"] == 1
    result = await run_turn(Model(reply), AgentTurnRequest.model_validate(TURN))
    assert result["usage"] == {"input_tokens": 0, "output_tokens": 0} and result["content"] == VERDICT


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [Hostile("content"), Hostile("tool_calls", content="x"), Hostile("response_metadata", content="x"), None])
async def test_a_turn_whose_reply_cannot_be_read_is_a_model_error_without_its_text(reply):
    with pytest.raises(TurnError) as failure:
        await run_turn(Model(reply), AgentTurnRequest.model_validate(TURN))
    assert failure.value.code == "model_error" and CANARY not in failure.value.message
    assert failure.value.__cause__ is None and failure.value.__suppress_context__


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    Hostile("content"), SimpleNamespace(content='{"safety": ' + "[" * 100000 + "]" * 100000 + "}"),
    SimpleNamespace(content='{"safety": {"score": ' + "1" * 5000 + "}}"),
])
async def test_a_verdict_that_cannot_be_read_is_a_judge_error_without_its_text(reply):
    with pytest.raises(JudgeError) as failure:
        await judge(Model(reply), criteria=["safety"], request="q", reply="a")
    assert CANARY not in str(failure.value) and failure.value.__suppress_context__
