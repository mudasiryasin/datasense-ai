"""Shared test setup.

Every test runs without a real Groq connection: the local .env file is not
read, Groq environment variables are removed, and creating a real Groq
client fails the test. Tests that need a client install a fake one.
"""

from types import SimpleNamespace

import pytest

from src import ai_insights


@pytest.fixture(autouse=True)
def no_real_groq(monkeypatch):
    monkeypatch.setattr(ai_insights, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("Tests must not create a real Groq client.")

    monkeypatch.setattr(ai_insights, "_create_client", refuse)


def make_response(content, finish_reason="stop"):
    """A minimal object shaped like a Groq chat completion response."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


class FakeClient:
    """Records calls and returns a canned response (or raises an error)."""

    def __init__(self, content="## Dataset Overview\nMocked insight text.", error=None):
        self.calls = []
        self.content = content
        self.error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return make_response(self.content)


@pytest.fixture
def fake_groq(monkeypatch):
    """Configure a fake API key and a fake client; returns the client."""
    client = FakeClient()
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(ai_insights, "_create_client", lambda api_key: client)
    return client
