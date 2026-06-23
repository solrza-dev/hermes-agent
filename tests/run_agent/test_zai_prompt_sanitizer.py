"""Regression tests for the Z.AI system-prompt sanitizer (issue #47685).

Z.AI's GLM Coding endpoint (https://api.z.ai/api/coding/paas/v4) content-
filters the literal phrase ``Hermes Agent`` in system/developer messages and
disguises the rejection as HTTP 429 / code 1305 ("service temporarily
overloaded").  The fix is a provider-gated sanitizer that rewrites the phrase
in the *wire copy* only, preserving stored history and prompt caching.

These tests exercise ``AIAgent._sanitize_zai_system_prompt`` against the real
shipped class (no mocking of the method itself).
"""
import pytest


def _import_agent():
    """Import run_agent lazily so test collection doesn't require a full env."""
    import run_agent
    return run_agent


class TestZaiPromptSanitizer:
    """Behavioral tests for _sanitize_zai_system_prompt."""

    @pytest.fixture
    def stub_zai(self):
        """Minimal stand-in carrying .provider='zai'."""
        from types import SimpleNamespace
        return SimpleNamespace(provider="zai")

    @pytest.fixture
    def stub_openrouter(self):
        from types import SimpleNamespace
        return SimpleNamespace(provider="openrouter")

    @pytest.fixture
    def sample_messages(self):
        return [
            {"role": "system", "content": "You are Hermes Agent. Hermes Agent again."},
            {"role": "user", "content": "Hermes Agent in user stays"},
            {"role": "system", "content": [{"type": "text", "text": "the Hermes Agent skill"}]},
            {"role": "developer", "content": "Powered by Hermes Agent"},
        ]

    def test_zai_system_string_content_sanitized(self, stub_zai, sample_messages):
        """Z.AI provider: 'Hermes Agent' in system string content → 'Hermes framework'."""
        run_agent = _import_agent()
        m = run_agent.AIAgent._sanitize_zai_system_prompt(
            stub_zai, [dict(x) for x in sample_messages]
        )
        assert m[0]["content"] == "You are Hermes framework. Hermes framework again."

    def test_zai_system_list_content_sanitized(self, stub_zai, sample_messages):
        """Z.AI provider: phrase replaced inside [{type:text,text:...}] blocks."""
        run_agent = _import_agent()
        m = run_agent.AIAgent._sanitize_zai_system_prompt(
            stub_zai, [dict(x) for x in sample_messages]
        )
        assert m[2]["content"][0]["text"] == "the Hermes framework skill"

    def test_zai_developer_role_sanitized(self, stub_zai, sample_messages):
        """Z.AI provider: developer role also sanitized."""
        run_agent = _import_agent()
        m = run_agent.AIAgent._sanitize_zai_system_prompt(
            stub_zai, [dict(x) for x in sample_messages]
        )
        assert m[3]["content"] == "Powered by Hermes framework"

    def test_user_messages_preserved(self, stub_zai, sample_messages):
        """Z.AI provider: user/tool messages are NOT touched."""
        run_agent = _import_agent()
        m = run_agent.AIAgent._sanitize_zai_system_prompt(
            stub_zai, [dict(x) for x in sample_messages]
        )
        assert m[1]["content"] == "Hermes Agent in user stays"

    def test_non_zai_provider_passthrough(self, stub_openrouter, sample_messages):
        """Non-zai providers: method is a no-op (identity)."""
        run_agent = _import_agent()
        orig = [dict(x) for x in sample_messages]
        out = run_agent.AIAgent._sanitize_zai_system_prompt(stub_openrouter, orig)
        # Content unchanged for non-zai
        assert out[0]["content"] == sample_messages[0]["content"]
        assert out[2]["content"][0]["text"] == sample_messages[2]["content"][0]["text"]

    def test_does_not_mutate_original(self, stub_zai, sample_messages):
        """The original message list must not be mutated (prompt caching safety)."""
        run_agent = _import_agent()
        original = [dict(x) for x in sample_messages]
        original_snapshot = [dict(x) for x in sample_messages]
        run_agent.AIAgent._sanitize_zai_system_prompt(stub_zai, original)
        # Originals untouched
        assert original[0]["content"] == original_snapshot[0]["content"]
        assert original[2]["content"][0]["text"] == original_snapshot[2]["content"][0]["text"]

    def test_no_phrase_no_change(self, stub_zai):
        """If 'Hermes Agent' doesn't appear, messages pass through unchanged."""
        run_agent = _import_agent()
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        out = run_agent.AIAgent._sanitize_zai_system_prompt(stub_zai, [dict(x) for x in msgs])
        assert out[0]["content"] == msgs[0]["content"]
        assert out[1]["content"] == msgs[1]["content"]

    def test_none_provider_safe(self, sample_messages):
        """If provider is None (uninitialized agent), method must not crash."""
        run_agent = _import_agent()
        from types import SimpleNamespace
        stub = SimpleNamespace(provider=None)
        out = run_agent.AIAgent._sanitize_zai_system_prompt(
            stub, [dict(x) for x in sample_messages]
        )
        # No crash; content unchanged
        assert out[0]["content"] == sample_messages[0]["content"]
