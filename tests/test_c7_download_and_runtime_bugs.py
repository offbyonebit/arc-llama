"""Tests for C7 download, runtime, agent command, and document bugs (M15, M16, M28, M29)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arc_llama.model_library import (
    _DOWNLOAD_SIZE_CACHE,
    cached_download_bytes,
    group_repo_files,
    remember_repo_download_sizes,
)


def test_m15_incomplete_or_unsized_split_is_unknown_and_not_cached() -> None:
    gib = 1024 * 1024 * 1024
    missing_repo = "org/missing-shard-repo"
    unsized_repo = "org/unsized-shard-repo"
    good_repo = "org/complete-split-repo"
    missing_files: list[tuple[str, int | None]] = [
        ("Model-Q4_K_M-00001-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00002-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00004-of-00004.gguf", 2 * gib),
        ("mmproj-F16.gguf", 512 * 1024 * 1024),
    ]
    unsized_files: list[tuple[str, int | None]] = [
        ("Split-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Split-Q4_K_M-00002-of-00002.gguf", None),
    ]
    good_files: list[tuple[str, int | None]] = [
        ("Good-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Good-Q4_K_M-00002-of-00002.gguf", 3 * gib),
    ]
    good_incomplete: list[tuple[str, int | None]] = [
        ("Good-Q4_K_M-00001-of-00002.gguf", 3 * gib),
    ]

    options, vision = group_repo_files(missing_files, 24576)
    assert vision is True
    assert len(options) == 1
    opt = options[0]
    assert opt.shards == 4
    assert opt.size_mb == 0
    assert opt.download_size_mb == 0
    assert opt.fit == "unknown"

    u_opts, _ = group_repo_files(unsized_files, 24576)
    assert len(u_opts) == 1
    assert u_opts[0].size_mb == 0
    assert u_opts[0].download_size_mb == 0
    assert u_opts[0].fit == "unknown"

    g_opts, _ = group_repo_files(good_files, 24576)
    assert len(g_opts) == 1
    assert g_opts[0].size_mb == 6144
    assert g_opts[0].download_size_mb == 6144
    assert g_opts[0].fit == "fits"

    try:
        _DOWNLOAD_SIZE_CACHE.pop((missing_repo, opt.file), None)
        remember_repo_download_sizes(missing_repo, missing_files)
        assert cached_download_bytes(missing_repo, opt.file) is None

        _DOWNLOAD_SIZE_CACHE.pop((unsized_repo, u_opts[0].file), None)
        remember_repo_download_sizes(unsized_repo, unsized_files)
        assert cached_download_bytes(unsized_repo, u_opts[0].file) is None

        # Complete sized split caches total; subsequent incomplete listing evicts stale cache.
        remember_repo_download_sizes(good_repo, good_files)
        assert cached_download_bytes(good_repo, g_opts[0].file) == 6 * gib
        remember_repo_download_sizes(good_repo, good_incomplete)
        assert cached_download_bytes(good_repo, g_opts[0].file) is None
    finally:
        _DOWNLOAD_SIZE_CACHE.pop((missing_repo, opt.file), None)
        _DOWNLOAD_SIZE_CACHE.pop((unsized_repo, u_opts[0].file), None)
        _DOWNLOAD_SIZE_CACHE.pop((good_repo, g_opts[0].file), None)


def test_m15_library_js_does_not_show_mmproj_total_when_main_size_unknown() -> None:
    lib_js = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "arc_llama"
        / "static"
        / "dashboard"
        / "library.js"
    ).read_text(encoding="utf-8")
    assert "!(option.size_mb > 0)" in lib_js


def test_m16_update_runtime_restores_history_and_cfg_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.config import Config, GPUConfig, PathsConfig
    from arc_llama.runtime_update import (
        _history_path,
        _write_history,
        read_history,
        rollback_runtime,
        update_runtime,
    )
    from arc_llama.server_caps import ServerCaps

    old_bin = tmp_path / "old" / "llama-server"
    new_bin = tmp_path / "new" / "llama-server"
    old_bin.parent.mkdir(parents=True)
    new_bin.parent.mkdir(parents=True)
    old_bin.write_bytes(b"old")
    new_bin.write_bytes(b"new")

    class _Installed:
        binary_path = str(new_bin)
        tag = "b13000"

    caps = ServerCaps(probed=True)

    def _make_cfg(state_name: str) -> Config:
        return Config(
            paths=PathsConfig(llama_server=str(old_bin), state_dir=str(tmp_path / state_name)),
            gpus=[
                GPUConfig(
                    pci_slot="0000:03:00.0",
                    sycl_index=0,
                    arch="battlemage",
                    vram_mb=24576,
                    enabled=True,
                    backend="sycl",
                ),
                GPUConfig(
                    pci_slot="0000:04:00.0",
                    sycl_index=1,
                    arch="battlemage",
                    vram_mb=24576,
                    enabled=True,
                    backend="vulkan",
                ),
                GPUConfig(
                    pci_slot="0000:05:00.0",
                    sycl_index=2,
                    arch="alchemist",
                    vram_mb=16384,
                    enabled=False,
                    backend="sycl",
                ),
            ],
        )

    def _fail_save(self: Config, path: Path | None = None) -> None:
        raise OSError("disk read-only")

    monkeypatch.setattr(Config, "save", _fail_save)

    # Case 1: no prior history.json exists; backend switch genuinely exercised.
    cfg1 = _make_cfg("state1")
    with pytest.raises(OSError, match="disk read-only"):
        update_runtime(
            cfg1,
            tmp_path / "config1.toml",
            backend="vulkan",
            installer=lambda *_a, **_kw: _Installed(),
            caps_probe=lambda _p: caps,
            canary=False,
        )
    assert cfg1.paths.llama_server == str(old_bin)
    assert [g.backend for g in cfg1.gpus] == ["sycl", "vulkan", "sycl"]
    assert not _history_path(cfg1).exists()
    assert rollback_runtime(cfg1, tmp_path / "config1.toml") is None

    # Case 2: prior rollback entry existed and must remain intact.
    older_bin = tmp_path / "older" / "llama-server"
    older_bin.parent.mkdir(parents=True)
    older_bin.write_bytes(b"older")
    cfg2 = _make_cfg("state2")
    prior = [
        {
            "previous": str(older_bin),
            "previous_backend": "vulkan",
            "installed": str(old_bin),
            "tag": "b12986",
            "at": 1700000000.0,
        }
    ]
    _write_history(cfg2, prior)
    with pytest.raises(OSError, match="disk read-only"):
        update_runtime(
            cfg2,
            tmp_path / "config2.toml",
            backend="vulkan",
            installer=lambda *_a, **_kw: _Installed(),
            caps_probe=lambda _p: caps,
            canary=False,
        )
    assert cfg2.paths.llama_server == str(old_bin)
    assert [g.backend for g in cfg2.gpus] == ["sycl", "vulkan", "sycl"]
    assert read_history(cfg2) == prior

    # Case 3: corrupt history.json bytes are restored verbatim on BaseException.
    cfg3 = _make_cfg("state3")
    hist3 = _history_path(cfg3)
    hist3.parent.mkdir(parents=True, exist_ok=True)
    corrupt = b"{not valid json\n"
    hist3.write_bytes(corrupt)

    def _interrupt_save(self: Config, path: Path | None = None) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(Config, "save", _interrupt_save)
    with pytest.raises(KeyboardInterrupt):
        update_runtime(
            cfg3,
            tmp_path / "config3.toml",
            backend="vulkan",
            installer=lambda *_a, **_kw: _Installed(),
            caps_probe=lambda _p: caps,
            canary=False,
        )
    assert cfg3.paths.llama_server == str(old_bin)
    assert [g.backend for g in cfg3.gpus] == ["sycl", "vulkan", "sycl"]
    assert hist3.read_bytes() == corrupt


def test_m28_prepare_windows_command_preserves_paths_and_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arc_llama.agent import tools

    monkeypatch.setattr(tools.sys, "platform", "linux")
    raw_linux = r"env FOO=1 C:\tools\pytest.exe tests\test_a.py"
    assert tools._prepare_windows_command(raw_linux) == raw_linux

    monkeypatch.setattr(tools.sys, "platform", "win32")
    assert (
        tools._prepare_windows_command(r"env FOO=1 C:\tools\pytest.exe tests\test_a.py")
        == r'set "FOO=1" && C:\tools\pytest.exe tests\test_a.py'
    )
    assert (
        tools._prepare_windows_command(
            """env FOO="a b" BAR='c d' EMPTY= PYTHONPATH=C:\\a\\b python -c "print(1 > 0)" | findstr True"""
        )
        == 'set "FOO=a b" && set "BAR=c d" && set "EMPTY=" && set "PYTHONPATH=C:\\a\\b" '
        '&& python -c "print(1 > 0)" | findstr True'
    )
    assert (
        tools._prepare_windows_command('env python -c "print(1)"')
        == 'python -c "print(1)"'
    )
    assert (
        tools._prepare_windows_command('env FOO="" BAR=\'\' echo hi')
        == 'set "FOO=" && set "BAR=" && echo hi'
    )
    assert (
        tools._prepare_windows_command('  env\tFOO=C:\\a\\\techo hi')
        == 'set "FOO=C:\\a\\" && echo hi'
    )
    # Quoted/malformed assignments never backtrack and split mid-value.
    for unchanged in (
        "env",
        "env FOO=1",
        "envfoo bar",
        "echo hi",
        'env FOO="a b"BAR echo hi',
        "env FOO='a b'BAR echo hi",
        'env FOO="a b"&&echo hi',
        'env FOO="unterminated echo hi',
        'env FOO="a\\"b" echo hi',
        "env FOO='a\"b' echo hi",
        'env FOO=a"b echo hi',
        "env FOO=a&&echo hi",
        'env FOO="a\nb" echo hi',
    ):
        assert tools._prepare_windows_command(unchanged) == unchanged


def test_m29_libreoffice_profile_uses_encoded_file_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.agent import documents

    monkeypatch.setattr(
        documents.shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )

    for folder_name, expected_token in (
        ("temp with space", "temp%20with%20space"),
        ("temp#hash", "temp%23hash"),
        ("temp 100%", "temp%20100%25"),
    ):
        workdir = tmp_path / folder_name
        workdir.mkdir()
        source = workdir / "deck.pptx"
        source.write_bytes(b"pptx")
        seen_cmds: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            _seen: list[list[str]] = seen_cmds,
            _wd: Path = workdir,
            **_kwargs: object,
        ) -> None:
            _seen.append(cmd)
            (_wd / "deck.pdf").write_bytes(b"%PDF-1.4")

        monkeypatch.setattr(documents.subprocess, "run", fake_run)
        out = documents._to_pdf(source, workdir)
        assert out == workdir / "deck.pdf"
        assert len(seen_cmds) == 1
        user_install = seen_cmds[0][1]
        assert user_install == f"-env:UserInstallation={(workdir.resolve() / 'profile').as_uri()}"
        assert expected_token in user_install
        assert " " not in user_install
        assert "#" not in user_install
