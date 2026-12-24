import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from pyromind_common.tools.utils import pyromind_api_client
from pyromind_common.tools.utils.pyromind_api_client import (
    AccessKeyExchangeError,
    get_api_key,
)


@pytest.fixture(autouse=True)
def key_exchange(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Mock, Mock]]:
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(
        pyromind_api_client,
        "time",
        SimpleNamespace(monotonic=clock, time=time.time),
    )
    exchange = Mock(return_value="account-access-key")
    monkeypatch.setattr(pyromind_api_client, "get_api_key", exchange)
    condition = pyromind_api_client._access_key_cache_condition
    with condition:
        pyromind_api_client._access_key_cache.clear()
    try:
        yield exchange, clock
    finally:
        with condition:
            pyromind_api_client._access_key_cache.clear()


def test_cached_key_reuses_effective_identity_across_timeouts(key_exchange):
    exchange, _ = key_exchange
    first = pyromind_api_client.get_cached_api_key(
        "pre", "login-token", {"Cookie": "auth_token=old; session=one"}, timeout=5
    )
    second = pyromind_api_client.get_cached_api_key(
        "pre", "login-token", {"cookie": "auth_token=other; session=one"}, timeout=30
    )

    assert first == second == "account-access-key"
    exchange.assert_called_once()


def test_rejected_key_only_invalidates_matching_cached_identity(key_exchange):
    exchange, _ = key_exchange
    exchange.side_effect = ["old", "other", "fresh"]
    headers = {"x-cluster": "cn-east-1#pre2"}
    read = pyromind_api_client.get_cached_api_key
    invalidate = pyromind_api_client.invalidate_cached_api_key
    assert read("pre2", "session", headers) == "old"
    assert read("pre2", "other-session", headers) == "other"
    invalidate("pre2", "session", headers, "old")
    assert read("pre2", "session", headers) == "fresh"
    # A second in-flight request was still using the first key.
    invalidate("pre2", "session", headers, "old")
    assert read("pre2", "session", headers) == "fresh"
    assert read("pre2", "other-session", headers) == "other"
    assert exchange.call_count == 3


def test_cached_key_refreshes_after_expiry(key_exchange):
    exchange, clock = key_exchange
    exchange.side_effect = ["first-access-key", "renewed-access-key"]

    assert pyromind_api_client.get_cached_api_key("pre", "login-token", {}) == (
        "first-access-key"
    )
    clock.return_value = 1799.0
    assert pyromind_api_client.get_cached_api_key("pre", "login-token", {}) == (
        "first-access-key"
    )
    clock.return_value = 1800.0
    assert pyromind_api_client.get_cached_api_key("pre", "login-token", {}) == (
        "renewed-access-key"
    )
    assert exchange.call_count == 2


@pytest.mark.parametrize(
    ("env", "token", "headers"),
    [
        ("pre", "other-login", {"cookie": "session=one"}),
        ("pre", "login-token", {"cookie": "session=two"}),
        (
            "pre",
            "login-token",
            {"cookie": "session=one", "authorization": "Bearer other-login"},
        ),
        (
            "pre",
            "login-token",
            {"cookie": "session=one", "x-cluster": "us-west-2#pre"},
        ),
        ("pre2", "login-token", {"cookie": "session=one"}),
    ],
    ids=["token", "cookie", "authorization", "cluster", "environment"],
)
def test_cached_key_isolates_request_identity(key_exchange, env, token, headers):
    exchange, _ = key_exchange
    exchange.side_effect = ["first-access-key", "other-access-key"]

    assert (
        pyromind_api_client.get_cached_api_key(
            "pre", "login-token", {"cookie": "session=one"}
        )
        == "first-access-key"
    )
    assert pyromind_api_client.get_cached_api_key(env, token, headers) == (
        "other-access-key"
    )
    assert exchange.call_count == 2


def test_failed_key_exchange_is_not_cached(key_exchange):
    exchange, _ = key_exchange
    exchange.side_effect = [AccessKeyExchangeError("unavailable"), "recovered-key"]

    with pytest.raises(AccessKeyExchangeError, match="unavailable"):
        pyromind_api_client.get_cached_api_key("pre", "login-token", {})
    assert pyromind_api_client.get_cached_api_key("pre", "login-token", {}) == (
        "recovered-key"
    )
    assert exchange.call_count == 2


def test_concurrent_requests_share_one_key_exchange(key_exchange, monkeypatch):
    exchange, _ = key_exchange
    started = Event()
    waiting = Event()
    release = Event()
    condition = pyromind_api_client._access_key_cache_condition
    original_wait = condition.wait

    def wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    def resolve(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return "shared-access-key"

    monkeypatch.setattr(condition, "wait", wait)
    exchange.side_effect = resolve

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            pyromind_api_client.get_cached_api_key, "pre", "login-token", {}
        )
        try:
            assert started.wait(timeout=5)
            second = pool.submit(
                pyromind_api_client.get_cached_api_key, "pre", "login-token", {}
            )
            assert waiting.wait(timeout=5)
        finally:
            release.set()
        assert (
            first.result(timeout=5) == second.result(timeout=5) == ("shared-access-key")
        )
    exchange.assert_called_once()


def test_original_key_exchange_still_queries_each_time(monkeypatch):
    response = httpx.Response(
        200, json={"success": True, "data": {"accessKey": "direct-key"}}
    )
    post = Mock(return_value=response)
    monkeypatch.setattr(pyromind_api_client.httpx, "post", post)
    monkeypatch.setattr(
        pyromind_api_client, "_build_sensitive_access_key_request", lambda token: "key"
    )

    assert get_api_key("pre", "login-token", {}) == "direct-key"
    assert get_api_key("pre", "login-token", {}) == "direct-key"
    assert post.call_count == 2
