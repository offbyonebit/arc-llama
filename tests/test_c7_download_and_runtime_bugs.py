"""Tests for C7 download, runtime, agent command, and document bugs (M15, M16, M28, M29)."""

from __future__ import annotations

from arc_llama.model_library import (
    _DOWNLOAD_SIZE_CACHE,
    cached_download_bytes,
    group_repo_files,
    remember_repo_download_sizes,
)


def test_m15_incomplete_or_unsized_split_is_unknown_and_not_cached() -> None:
    gib = 1024 * 1024 * 1024
    # 4-shard repo missing shard 3 (with companion projector present).
    missing_repo = "org/missing-shard-repo"
    missing_files: list[tuple[str, int | None]] = [
        ("Model-Q4_K_M-00001-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00002-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00004-of-00004.gguf", 2 * gib),
        ("mmproj-F16.gguf", 512 * 1024 * 1024),
    ]
    options, vision = group_repo_files(missing_files, 24576)
    assert vision is True
    assert len(options) == 1
    opt = options[0]
    assert opt.shards == 4
    assert opt.size_mb == 0
    assert opt.download_size_mb == 0
    assert opt.fit == "unknown"

    _DOWNLOAD_SIZE_CACHE.pop((missing_repo, opt.file), None)
    remember_repo_download_sizes(missing_repo, missing_files)
    assert cached_download_bytes(missing_repo, opt.file) is None

    # 2-shard repo with shard 2 size None.
    unsized_repo = "org/unsized-shard-repo"
    unsized_files: list[tuple[str, int | None]] = [
        ("Split-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Split-Q4_K_M-00002-of-00002.gguf", None),
    ]
    u_opts, _ = group_repo_files(unsized_files, 24576)
    assert len(u_opts) == 1
    assert u_opts[0].size_mb == 0
    assert u_opts[0].download_size_mb == 0
    assert u_opts[0].fit == "unknown"
    _DOWNLOAD_SIZE_CACHE.pop((unsized_repo, u_opts[0].file), None)
    remember_repo_download_sizes(unsized_repo, unsized_files)
    assert cached_download_bytes(unsized_repo, u_opts[0].file) is None

    # Complete sized split still reports summed size, fits, and caches total.
    good_repo = "org/complete-split-repo"
    good_files: list[tuple[str, int | None]] = [
        ("Good-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Good-Q4_K_M-00002-of-00002.gguf", 3 * gib),
    ]
    g_opts, _ = group_repo_files(good_files, 24576)
    assert len(g_opts) == 1
    assert g_opts[0].size_mb == 6144
    assert g_opts[0].download_size_mb == 6144
    assert g_opts[0].fit == "fits"
    remember_repo_download_sizes(good_repo, good_files)
    assert cached_download_bytes(good_repo, g_opts[0].file) == 6 * gib
    _DOWNLOAD_SIZE_CACHE.pop((good_repo, g_opts[0].file), None)


def test_m16_update_runtime_restores_history_and_cfg_on_save_error(
    tmp_path: object, monkeypatch: object
) -> None:
    from pathlib import Path

    import pytest

    from arc_llama.config import Config, GPUConfig, PathsConfig
    from arc_llama.runtime_update import (
        _history_path,
        _write_history,
        read_history,
        rollback_runtime,
        update_runtime,
    )
    from arc_llama.server_caps import ServerCaps

    root = Path(str(tmp_path))
    old_bin = root / "old" / "llama-server"
    new_bin = root / "new" / "llama-server"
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
            paths=PathsConfig(llama_server=str(old_bin), state_dir=str(root / state_name)),
            gpus=[
                GPUConfig(
                    pci_slot="0000:03:00.0",
                    sycl_index=0,
                    arch="battlemage",
                    vram_mb=24576,
                    enabled=True,
                    backend="sycl",
                )
            ],
        )

    def _fail_save(self: Config, path: Path | None = None) -> None:
        raise OSError("disk read-only")

    mp: pytest.MonkeyPatch = monkeypatch  # type: ignore[assignment]
    mp.setattr(Config, "save", _fail_save)

    # Case 1: no prior history.json exists.
    cfg1 = _make_cfg("state1")
    with pytest.raises(OSError, match="disk read-only"):
        update_runtime(
            cfg1,
            root / "config1.toml",
            installer=lambda *_a, **_kw: _Installed(),
            caps_probe=lambda _p: caps,
            canary=False,
        )
    assert cfg1.paths.llama_server == str(old_bin)
    assert cfg1.gpus[0].backend == "sycl"
    assert not _history_path(cfg1).exists()
    assert rollback_runtime(cfg1, root / "config1.toml") is None

    # Case 2: prior rollback entry existed and must remain intact.
    older_bin = root / "older" / "llama-server"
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
            root / "config2.toml",
            installer=lambda *_a, **_kw: _Installed(),
            caps_probe=lambda _p: caps,
            canary=False,
        )
    assert cfg2.paths.llama_server == str(old_bin)
    assert cfg2.gpus[0].backend == "sycl"
    assert read_history(cfg2) == prior


def test_m28_prepare_windows_command_preserves_paths_and_quotes(monkeypatch: object) -> None:
    import pytest

    from arc_llama.agent import tools

    mp: pytest.MonkeyPatch = monkeypatch  # type: ignore[assignment]
    mp.setattr(tools.sys, "platform", "linux")
    raw_linux = r"env FOO=1 C:\tools\pytest.exe tests\test_a.py"
    assert tools._prepare_windows_command(raw_linux) == raw_linux

    mp.setattr(tools.sys, "platform", "win32")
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
    assert tools._prepare_windows_command("env") == "env"
    assert tools._prepare_windows_command("env FOO=1") == "env FOO=1"
    assert tools._prepare_windows_command("envfoo bar") == "envfoo bar"
    assert tools._prepare_windows_command("echo hi") == "echo hi"


def test_m29_libreoffice_profile_uses_encoded_file_uri(
    tmp_path: object, monkeypatch: object
) -> None:
    from pathlib import Path

    import pytest

    from arc_llama.agent import documents

    root = Path(str(tmp_path))
    mp: pytest.MonkeyPatch = monkeypatch  # type: ignore[assignment]
    mp.setattr(documents.shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None)

    for folder_name, expected_token in (
        ("temp with space", "temp%20with%20space"),
        ("temp#hash", "temp%23hash"),
    ):
        workdir = root / folder_name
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

        mp.setattr(documents.subprocess, "run", fake_run)
        out = documents._to_pdf(source, workdir)
        assert out == workdir / "deck.pdf"
        assert len(seen_cmds) == 1
        user_install = seen_cmds[0][1]
        assert user_install.startswith("-env:UserInstallation=file://")
        assert expected_token in user_install
        assert " " not in user_install
        assert "#" not in user_install
