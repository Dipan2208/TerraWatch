import pytest

from fetch_live_weather import (
    MAX_RESPONSE_BYTES,
    fetch_live_weather,
)


class FakeResponse:
    def __init__(self, headers=None, chunks=None):
        self.headers = headers or {}
        self.chunks = chunks or []
        self.closed = False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield from self.chunks

    def close(self):
        self.closed = True


def test_rejects_oversized_declared_response(monkeypatch):
    response = FakeResponse(
        headers={
            "Content-Length": str(MAX_RESPONSE_BYTES + 1)
        }
    )

    monkeypatch.setattr(
        "fetch_live_weather.requests.get",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(ValueError, match="exceeds the 2 MB limit"):
        fetch_live_weather(16.5131, 80.5160)

    assert response.closed


def test_rejects_oversized_stream_without_content_length(monkeypatch):
    response = FakeResponse(
        chunks=[
            b"x" * MAX_RESPONSE_BYTES,
            b"x",
        ]
    )

    monkeypatch.setattr(
        "fetch_live_weather.requests.get",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(ValueError, match="exceeds the 2 MB limit"):
        fetch_live_weather(16.5131, 80.5160)

    assert response.closed