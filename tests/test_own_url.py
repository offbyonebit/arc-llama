"""Arc Llama reaching itself: 0.0.0.0 is where it listens, not an address. Windows refuses to connect to it."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import arc_llama
from arc_llama.config import ServerConfig
from arc_llama.network_info import own_url


@pytest.mark.parametrize("host, url", [
    ("127.0.0.1", "http://127.0.0.1:11437"),
    ("0.0.0.0", "http://127.0.0.1:11437"),
    ("localhost", "http://127.0.0.1:11437"),
    ("192.168.1.20", "http://192.168.1.20:11437"),
    ("::", "http://[::1]:11437"),
    ("::1", "http://[::1]:11437"),
    ("[::1]", "http://[::1]:11437"),
])
def test_own_url(host: str, url: str) -> None:
    assert own_url(ServerConfig(host=host, port=11437)) == url


def test_nobody_builds_that_address_by_hand() -> None:
    src = Path(arc_llama.__file__).parent
    by_hand = [p.name for p in src.rglob("*.py") if re.search(r"http://\{[\w.]*server\.host\}", p.read_text(encoding="utf-8"))]
    assert by_hand == []
