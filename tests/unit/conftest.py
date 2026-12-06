import pytest
import tiktoken


class WordEncoding:
    """Offline stand-in for a tiktoken encoding: one token per word."""

    def encode(self, text, **_kwargs):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


@pytest.fixture(autouse=True)
def offline_tiktoken(monkeypatch):
    # tiktoken downloads encodings on first use; keep unit tests offline.
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: WordEncoding())
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda name: WordEncoding())
