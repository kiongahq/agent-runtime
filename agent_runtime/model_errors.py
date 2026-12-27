"""Says why a model call failed, in words that are safe to show.

The text of an exception can hold the prompt, the reply or a credential, so only its
class, the HTTP status and a short provider code are used. Shared by agent turns, the
designer's runs and its judge. Imports no provider SDK and no web framework.
"""

from __future__ import annotations

import math
import re
import time
from email.utils import parsedate_to_datetime
from typing import Any, Iterator

MAX_RETRY_AFTER_SECONDS = 86400
PROVIDER_CODE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
# Matched by class name across the MRO so this works for the openai and anthropic SDKs
# and for whichever HTTP client they use, without importing any of them.
CONNECTION_ERRORS = {
    "APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ConnectionError",
    "ReadError", "ReadTimeout", "RemoteProtocolError", "TimeoutError", "TimeoutException", "TransportError",
}
# Raised by the SDKs when an answer arrived with status 200 but is an error, is not
# JSON, or has no choices in it.
ANSWER_ERRORS = {"ValueError", "KeyError", "TypeError", "AttributeError", "IndexError"}

# The contract's error code, the message, and the seconds to wait before another try.
Failure = tuple[str, str, "int | None"]


def chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _status(error: BaseException) -> int | None:
    for value in (getattr(error, "status_code", None), getattr(getattr(error, "response", None), "status_code", None)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def parse_retry_after(headers: Any, now: float | None = None) -> int | None:
    """Whole seconds to wait, or None so the gateway applies its own backoff.

    Accepts ``retry-after-ms``, delta seconds and the HTTP date form. A value of zero or
    less, or anything unparseable, is None: honoring it would mean retrying at once.
    """
    if headers is None:
        return None
    try:
        millis, value = headers.get("retry-after-ms"), headers.get("retry-after")
    except AttributeError:
        return None
    seconds: float | None = None
    try:
        if millis is not None:
            seconds = float(millis) / 1000
        elif value is not None:
            seconds = float(value)
    except (TypeError, ValueError):
        seconds = None
    if seconds is None and isinstance(value, str):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now)
        except (TypeError, ValueError):
            return None
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(math.ceil(seconds), MAX_RETRY_AFTER_SECONDS)


def describe(error: BaseException) -> Failure:
    """Reduce any provider failure to a code and a message, reading only safe attributes."""
    for item in chain(error):
        status = _status(item)
        if status is not None:
            return _describe_status(item, status)
    names = {cls.__name__ for item in chain(error) for cls in type(item).__mro__}
    kind = type(error).__name__
    if names & CONNECTION_ERRORS:
        return "provider_unavailable", f"could not reach the model provider ({kind})", None
    if "MissingLLMConfiguration" in names:
        # The SDK's message names environment variables only.
        return "model_error", f"model backend is not configured: {error}", None
    if names & ANSWER_ERRORS:
        return "model_error", f"the model provider gave no usable answer; its log may say why ({kind})", None
    return "model_error", f"model call failed ({kind})", None


def _describe_status(error: BaseException, status: int) -> Failure:
    kind = type(error).__name__
    code = getattr(error, "code", None)
    detail = f"HTTP {status}, {kind}"
    if isinstance(code, str) and PROVIDER_CODE.match(code):
        detail += f", {code}"
    retry_after = parse_retry_after(getattr(getattr(error, "response", None), "headers", None))
    if status == 429:
        if code == "insufficient_quota":
            return "provider_unavailable", f"model provider quota is exhausted ({detail})", retry_after
        return "rate_limited", f"model provider rate limit ({detail})", retry_after
    if status >= 500 or status in (408, 409):
        return "provider_unavailable", f"model provider is unavailable ({detail})", retry_after
    if status in (401, 403):
        return "model_error", f"model provider refused the configured credentials ({detail})", None
    if status == 404:
        return "model_error", f"model provider does not know the configured model ({detail})", None
    return "invalid_request", f"model provider rejected the request ({detail})", None
