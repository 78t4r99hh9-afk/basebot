"""HTTP plumbing: a tiny JSON transport protocol, a real httpx implementation,
record/replay transports for deterministic tests, and a token-bucket limiter.

Read-only by construction: transports only expose GET and JSON POST (the latter
used solely for JSON-RPC eth_call / eth_blockNumber).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import httpx

from basebot.clock import Clock
from basebot.config import HttpConfig, RetryConfig, SourceConfig
from basebot.constants import (
    FIXTURE_KEY_DIGEST_CHARS,
    HTTP_SERVER_ERROR,
    HTTP_TOO_MANY_REQUESTS,
    SECONDS_PER_MINUTE,
)


class SourceError(Exception):
    """A data source failed: network error, bad status, bad JSON or bad schema."""

    def __init__(self, msg: str, status: int | None = None, transient: bool = False) -> None:
        super().__init__(msg)
        self.status = status
        self.transient = transient


class RateLimited(SourceError):
    """The local rate limiter refused a non-blocking request."""


class Retrier:
    """Retries transient failures with linear backoff. Never used on the hot path."""

    def __init__(self, cfg: RetryConfig, sleep: Callable[[float], None] | None) -> None:
        self.cfg, self.sleep = cfg, sleep

    def __call__[T](self, fn: Callable[[], T]) -> T:
        attempt = 1
        while True:
            try:
                return fn()
            except SourceError as e:
                if not e.transient or self.sleep is None or attempt >= self.cfg.attempts:
                    raise
                self.sleep(self.cfg.backoff_seconds * attempt)
                attempt += 1


class Transport(Protocol):
    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any: ...
    def post_json(self, url: str, body: Any) -> Any: ...


def request_key(method: str, url: str, params: Mapping[str, str] | None, body: Any) -> str:
    """Stable identifier for a request, used to file and look up recordings."""
    q = "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
    b = json.dumps(body, sort_keys=True, separators=(",", ":")) if body is not None else ""
    digest = hashlib.sha256(f"{method} {url}?{q} {b}".encode()).hexdigest()
    return (
        f"{method} {url}?{q} #{digest[:FIXTURE_KEY_DIGEST_CHARS]}" if b else f"{method} {url}?{q}"
    )


class HttpxTransport:
    def __init__(self, cfg: HttpConfig, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(
            timeout=cfg.timeout_seconds,
            headers={"User-Agent": cfg.user_agent, "Accept": "application/json"},
            follow_redirects=False,
        )

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        return self._send(lambda: self._client.get(url, params=dict(params or {})))

    def post_json(self, url: str, body: Any) -> Any:
        return self._send(lambda: self._client.post(url, json=body))

    @staticmethod
    def _send(fn: Callable[[], httpx.Response]) -> Any:
        try:
            r = fn()
        except httpx.HTTPError as e:
            raise SourceError(f"{type(e).__name__}: {e}", transient=True) from e
        if not r.is_success:
            code = r.status_code
            transient = code == HTTP_TOO_MANY_REQUESTS or code >= HTTP_SERVER_ERROR
            raise SourceError(
                f"HTTP {code} from {r.request.url.host}", status=code, transient=transient
            )
        try:
            return r.json()
        except ValueError as e:
            raise SourceError(f"invalid JSON from {r.request.url.host}") from e

    def close(self) -> None:
        self._client.close()


class RecordingTransport:
    """Wraps a real transport and saves every response, for building fixtures."""

    def __init__(self, inner: Transport) -> None:
        self.inner = inner
        self.recorded: dict[str, Any] = {}

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        out = self.inner.get_json(url, params)
        self.recorded[request_key("GET", url, params, None)] = out
        return out

    def post_json(self, url: str, body: Any) -> Any:
        out = self.inner.post_json(url, body)
        self.recorded[request_key("POST", url, None, body)] = out
        return out

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.recorded, indent=1, sort_keys=True) + "\n")


class FixtureTransport:
    """Replays recorded responses. An unrecorded request is an error, never a guess."""

    def __init__(self, responses: Mapping[str, Any]) -> None:
        self.responses = dict(responses)
        self.calls: list[str] = []

    @classmethod
    def load(cls, path: Path) -> FixtureTransport:
        return cls(json.loads(path.read_text()))

    def _get(self, key: str) -> Any:
        self.calls.append(key)
        if key not in self.responses:
            raise SourceError(f"no recorded response for {key}")
        val = self.responses[key]
        if isinstance(val, dict) and "__error__" in val:
            raise SourceError(str(val["__error__"]))
        return val

    def get_json(self, url: str, params: Mapping[str, str] | None = None) -> Any:
        return self._get(request_key("GET", url, params, None))

    def post_json(self, url: str, body: Any) -> Any:
        return self._get(request_key("POST", url, None, body))


class RateLimiter:
    """Token bucket. Thread-safe. Hot-path callers use try_acquire (never wait)."""

    def __init__(
        self,
        requests_per_minute: float,
        burst: int,
        clock: Clock,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.rate_per_s = requests_per_minute / SECONDS_PER_MINUTE
        self.capacity = float(burst)
        self.tokens = float(burst)
        self.clock = clock
        self.sleep = sleep
        self.last = clock.monotonic()
        self._lock = threading.Lock()

    @classmethod
    def for_source(
        cls, cfg: SourceConfig, clock: Clock, sleep: Callable[[float], None] | None = None
    ) -> RateLimiter:
        return cls(cfg.requests_per_minute, cfg.burst, clock, sleep)

    def _refill(self) -> None:
        now = self.clock.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate_per_s)
        self.last = now

    def try_acquire(self, n: int = 1) -> bool:
        if n > self.capacity:
            raise ValueError(f"request of {n} exceeds burst capacity {self.capacity:g}")
        with self._lock:
            self._refill()
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False

    def acquire(self, block: bool, n: int = 1) -> None:
        while not self.try_acquire(n):
            if not block or self.sleep is None:
                raise RateLimited("local rate limit reached")
            with self._lock:
                wait = (n - self.tokens) / self.rate_per_s
            self.sleep(wait)
