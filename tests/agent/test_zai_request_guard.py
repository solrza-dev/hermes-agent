"""Tests for Z.AI request concurrency/cooldown guard.

Z.AI GLM Coding Plan can return fake/ambiguous HTTP 429s under concurrent
pressure.  The guard serializes/limits requests per process and records a short
cooldown after fast 429-style failures so multiple Hermes sessions don't keep
hammering the provider in lock-step.
"""
from types import SimpleNamespace

import pytest


class Dummy429(Exception):
    def __str__(self):
        return '{"error":{"code":"1305","message":"The service may be temporarily overloaded"}}'


def test_zai_guard_is_active_only_for_zai_provider():
    from agent.zai_request_guard import is_zai_provider

    assert is_zai_provider(SimpleNamespace(provider="zai")) is True
    assert is_zai_provider(SimpleNamespace(provider="ZAI")) is True
    assert is_zai_provider(SimpleNamespace(provider="openrouter")) is False
    assert is_zai_provider(SimpleNamespace(provider=None)) is False


def test_default_max_concurrent_matches_zai_pro_plan(monkeypatch):
    import agent.zai_request_guard as guard

    monkeypatch.delenv("HERMES_ZAI_MAX_CONCURRENT_REQUESTS", raising=False)
    assert guard._max_concurrent() == 10


def test_zai_guard_context_runs_callable_for_zai(monkeypatch):
    import agent.zai_request_guard as guard

    guard.clear_zai_request_cooldown()
    calls = []
    with guard.zai_request_guard(SimpleNamespace(provider="zai")):
        calls.append("inside")
    assert calls == ["inside"]


def test_non_zai_guard_is_noop(monkeypatch):
    import agent.zai_request_guard as guard

    guard.clear_zai_request_cooldown()
    with guard.zai_request_guard(SimpleNamespace(provider="openrouter")):
        pass
    assert guard.zai_request_cooldown_remaining() == 0


def test_fast_429_records_cooldown(monkeypatch):
    import agent.zai_request_guard as guard

    now = {"value": 1000.0}
    monkeypatch.setattr(guard.time, "time", lambda: now["value"])
    monkeypatch.setenv("HERMES_ZAI_429_COOLDOWN_SECONDS", "30")
    guard.clear_zai_request_cooldown()

    guard.record_zai_request_failure(Dummy429(), elapsed=0.6)
    remaining = guard.zai_request_cooldown_remaining()
    assert 29 <= remaining <= 30

    now["value"] += 31
    assert guard.zai_request_cooldown_remaining() == 0


def test_slow_429_does_not_record_cooldown(monkeypatch):
    import agent.zai_request_guard as guard

    monkeypatch.setenv("HERMES_ZAI_429_COOLDOWN_SECONDS", "30")
    guard.clear_zai_request_cooldown()
    guard.record_zai_request_failure(Dummy429(), elapsed=5.0)
    assert guard.zai_request_cooldown_remaining() == 0


def test_non_429_does_not_record_cooldown(monkeypatch):
    import agent.zai_request_guard as guard

    monkeypatch.setenv("HERMES_ZAI_429_COOLDOWN_SECONDS", "30")
    guard.clear_zai_request_cooldown()
    guard.record_zai_request_failure(RuntimeError("boom"), elapsed=0.2)
    assert guard.zai_request_cooldown_remaining() == 0


def test_active_cooldown_raises_before_request(monkeypatch):
    import agent.zai_request_guard as guard

    now = {"value": 2000.0}
    monkeypatch.setattr(guard.time, "time", lambda: now["value"])
    monkeypatch.setenv("HERMES_ZAI_429_COOLDOWN_SECONDS", "30")
    guard.clear_zai_request_cooldown()
    guard.record_zai_request_failure(Dummy429(), elapsed=0.4)

    with pytest.raises(guard.ZaiCooldownActive):
        with guard.zai_request_guard(SimpleNamespace(provider="zai")):
            pass

    now["value"] += 31
    with guard.zai_request_guard(SimpleNamespace(provider="zai")):
        pass
