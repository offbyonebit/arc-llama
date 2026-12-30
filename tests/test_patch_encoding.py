from __future__ import annotations

from pathlib import Path

import pytest

from arc_llama.agent.tools import apply_patch, patch_file_bytes


def test_apply_patch_preserves_latin1_bytes_and_crlf(tmp_path: Path) -> None:
    target = tmp_path / "legacy.txt"
    original = b"header caf\xe9\r\nalpha = 1\r\nbeta = 2\r\nfooter na\xefve\r\n"
    target.write_bytes(original)

    res = apply_patch("legacy.txt", "alpha = 1", "alpha = 10", tmp_path)
    assert not res.error
    expected = b"header caf\xe9\r\nalpha = 10\r\nbeta = 2\r\nfooter na\xefve\r\n"
    assert target.read_bytes() == expected


def test_apply_patch_multiline_lf_matches_crlf_latin1(tmp_path: Path) -> None:
    target = tmp_path / "legacy.txt"
    original = b"header caf\xe9\r\nalpha = 1\r\nbeta = 2\r\nfooter na\xefve\r\n"
    target.write_bytes(original)

    res = apply_patch("legacy.txt", "alpha = 1\nbeta = 2", "alpha = 9\nbeta = 8", tmp_path)
    assert not res.error
    expected = b"header caf\xe9\r\nalpha = 9\r\nbeta = 8\r\nfooter na\xefve\r\n"
    assert target.read_bytes() == expected


def test_patch_refuses_replacement_char_on_non_utf8(tmp_path: Path) -> None:
    target = tmp_path / "legacy.txt"
    original = b"caf\xe9\r\nvalue = 1\r\n"
    target.write_bytes(original)

    res = apply_patch("legacy.txt", "caf\ufffd", "coffee", tmp_path)
    assert res.error
    assert "non-UTF-8" in res.content
    assert target.read_bytes() == original


def test_patch_file_bytes_single_to_multiline_and_encoding_error(tmp_path: Path) -> None:
    target = tmp_path / "legacy.txt"
    target.write_bytes(b"caf\xe9\r\none\r\n")

    out, replaced = patch_file_bytes(target, "one", "two\nthree")
    assert replaced == 1
    assert out == b"caf\xe9\r\ntwo\r\nthree\r\n"

    with pytest.raises(ValueError, match="cannot be encoded"):
        patch_file_bytes(target, "one", "one \U0001f600")

    with pytest.raises(ValueError, match="size limit"):
        patch_file_bytes(target, "one", "x" * 100, max_bytes=20)
