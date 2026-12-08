from collections.abc import Iterator
from contextlib import contextmanager
import re

from google.genai.errors import APIError


class RagError(Exception):
    """An operational error suitable for a CLI diagnostic."""


class GeminiRateLimitError(RagError):
    def __init__(self, message: str, retry_after: float | None):
        super().__init__(message)
        self.retry_after = retry_after


def _retry_after(error: APIError) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    header = headers.get("retry-after", "")
    if re.fullmatch(r"\d{1,8}", header):
        return float(header)
    try:
        details = response.json().get("error", {}).get("details", [])
    except (AttributeError, TypeError, ValueError):
        return None
    for detail in details:
        delay = detail.get("retryDelay", "")
        if detail.get("@type", "").endswith(".RetryInfo") and re.fullmatch(r"\d+(?:\.\d+)?s", delay):
            return float(delay[:-1])
    return None


@contextmanager
def gemini_request(operation: str) -> Iterator[None]:
    try:
        yield
    except APIError as error:
        status = error.code
        if status in (401, 403):
            hint = " Check the Gemini API key and model access."
        elif status == 429:
            hint = " Check the Gemini project quota or retry later."
        else:
            hint = ""
        headers = getattr(getattr(error, "response", None), "headers", {}) or {}
        request_id = headers.get("x-goog-request-id") or headers.get("x-request-id")
        if request_id and re.fullmatch(r"[A-Za-z0-9._:/-]{1,128}", request_id):
            hint += f" Request ID {request_id}."
        message = f"Gemini {operation} failed (HTTP {status}).{hint}"
        if status == 429:
            raise GeminiRateLimitError(message, _retry_after(error)) from None
        raise RagError(message) from None
    except Exception as error:
        raise RagError(f"Gemini {operation} failed ({type(error).__name__}).") from None
