"""Registration for local llama.cpp runtime management commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from arc_llama.config import Config
from arc_llama.runtime import _find_llama_server
from arc_llama.runtime_pin import LLAMA_CPP_BUILD


def register_runtime_commands(
    cli: click.Group, *, console: Console, load_config: Any, save_or_die: Any
) -> dict[str, Any]:
    """Register runtime inspection, selection, installation, and rollback commands."""
    # ===========================================================================
    # install-runtime
    # ===========================================================================

    @cli.group("runtime")
    def runtime_group() -> None:
        """Inspect and select installed llama.cpp runtimes."""

    def _installed_runtimes(cfg: Config) -> list[tuple[str, str, Path, dict[str, Any]]]:
        """Return (tag, backend, binary, marker) for complete local installs."""
        root = Path(cfg.paths.state_dir).expanduser() / "runtime"
        found: list[tuple[str, str, Path, dict[str, Any]]] = []
        if not root.is_dir():
            return found
        for install_dir in sorted(root.glob("llama-*-*")):
            if not install_dir.is_dir():
                continue
            marker_path = install_dir / ".arc-llama-runtime.json"
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                marker = {}
            if not isinstance(marker, dict):
                marker = {}
            binary = _find_llama_server(install_dir)
            if binary is None:
                continue
            tag = str(marker.get("tag") or install_dir.name.split("-")[1])
            backend = str(marker.get("backend") or install_dir.name.rsplit("-", 1)[-1])
            found.append((tag, backend, binary, marker))
        return found

    @runtime_group.command("list")
    @click.pass_context
    def runtime_list_cmd(ctx: click.Context) -> None:
        """List complete runtimes installed in Arc Llama's state directory."""
        from arc_llama.runtime_update import dir_size_bytes, format_size, runtime_install_dir

        cfg = load_config(ctx.obj["config_path"])
        runtimes = _installed_runtimes(cfg)
        if not runtimes:
            console.print("[yellow]No installed Arc Llama runtimes found.[/yellow]")
            return
        root = Path(cfg.paths.state_dir).expanduser() / "runtime"
        active = Path(cfg.paths.llama_server).expanduser().resolve()
        table = Table(title="Installed llama.cpp runtimes")
        table.add_column("Tag")
        table.add_column("Backend")
        table.add_column("Active")
        table.add_column("Size", justify="right")
        table.add_column("Path")
        for tag, backend, binary, _marker in runtimes:
            folder = runtime_install_dir(binary, root) or binary.parent
            size = format_size(dir_size_bytes(folder))
            table.add_row(tag, backend, "yes" if binary.resolve() == active else "", size, str(binary))
        console.print(table)

    @runtime_group.command("use")
    @click.argument("tag")
    @click.option("--backend", type=click.Choice(["vulkan", "sycl"]), default=None, help="Backend of the installed runtime to select.")
    @click.pass_context
    def runtime_use_cmd(ctx: click.Context, tag: str, backend: str | None) -> None:
        """Select an already-installed runtime by release tag."""
        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        candidates = [item for item in _installed_runtimes(cfg) if item[0] == tag]
        if backend is not None:
            candidates = [item for item in candidates if item[1] == backend]
        if not candidates:
            suffix = f"/{backend}" if backend else ""
            raise click.ClickException(f"No installed runtime found for {tag}{suffix}.")
        if len(candidates) > 1:
            choices = ", ".join(item[1] for item in candidates)
            raise click.ClickException(
                f"Multiple runtimes found for {tag}: {choices}; pass --backend."
            )
        selected_tag, selected_backend, binary, _marker = candidates[0]
        cfg.paths.llama_server = str(binary)
        for gpu in cfg.gpus:
            if gpu.enabled:
                gpu.backend = selected_backend
        save_or_die(cfg, cfg_path)
        console.print(f"[green]Selected[/green] {selected_tag}/{selected_backend} · {binary}")

    @runtime_group.command("update")
    @click.option(
        "--backend",
        type=click.Choice(["vulkan", "sycl"]),
        default=None,
        help="Backend to fetch (default: the enabled GPU's backend).",
    )
    @click.option(
        "--runtime-version",
        "runtime_version",
        default="latest",
        show_default=True,
        help="llama.cpp release tag (e.g. b10092) or 'latest'.",
    )
    @click.option("--canary-model", default=None, help="Registered model to test with.")
    @click.option(
        "--no-canary",
        is_flag=True,
        help="Skip the trial launch; only check the candidate's flags.",
    )
    @click.option("--dry-run", is_flag=True, help="Install and test, but keep the current runtime.")
    @click.option("--allow-known-bad", is_flag=True, help="Explicitly allow a runtime on the shipped known-bad list.")
    @click.pass_context
    def runtime_update_cmd(
        ctx: click.Context,
        backend: str | None,
        runtime_version: str,
        canary_model: str | None,
        no_canary: bool,
        dry_run: bool,
        allow_known_bad: bool,
    ) -> None:
        """Install a newer llama.cpp beside the current one and switch only if it passes.

        The candidate must support every flag your recipes use, then start one
        registered model (the smallest, or --canary-model) and answer a short
        prompt. Otherwise the current runtime stays selected. Stop
        `arc-llama serve` first if it has a model loaded: the canary respects the
        single-resident lock.
        """
        from arc_llama.runtime import RuntimeInstallError
        from arc_llama.runtime_update import update_runtime

        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        console.print(
            f"[bold]Checking llama.cpp {runtime_version}[/bold] (current: {cfg.paths.llama_server})"
        )
        try:
            result = update_runtime(
                cfg,
                cfg_path,
                backend=backend,
                version=runtime_version,
                canary_model=canary_model,
                canary=not no_canary,
                dry_run=dry_run,
                allow_known_bad=allow_known_bad,
            )
        except RuntimeInstallError as exc:
            raise click.ClickException(f"download failed: {exc}") from exc
        if result.status == "up_to_date":
            console.print(f"[green]Already on {result.tag}.[/green]")
            return
        console.print(f"  candidate: {result.candidate} ({result.tag})")
        if result.canary is not None:
            marker = "[green]passed[/green]" if result.canary.ok else "[red]failed[/red]"
            timing = f" in {result.canary.seconds:.0f}s" if result.canary.seconds else ""
            console.print(
                f"  canary:    {marker} on {result.canary.model}{timing}: {result.canary.detail}"
            )
        if result.status == "rejected":
            console.print("[red]Kept the current runtime.[/red] The candidate stays installed:")
            for problem in result.problems:
                console.print(f"  - {problem}")
            sys.exit(1)
        if result.status == "dry_run":
            console.print("[green]Candidate passed.[/green] Dry run: config unchanged.")
            console.print(f"Select it with: [bold]arc-llama runtime use {result.tag}[/bold]")
            return
        console.print(
            f"[green]Switched to {result.tag}.[/green] Restart arc-llama serve to use it."
        )
        console.print("Undo with: [bold]arc-llama runtime rollback[/bold]")

    @runtime_group.command("rollback")
    @click.pass_context
    def runtime_rollback_cmd(ctx: click.Context) -> None:
        """Return to the runtime that the last `runtime update` replaced."""
        from arc_llama.runtime_update import rollback_runtime

        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        restored = rollback_runtime(cfg, cfg_path)
        if restored is None:
            raise click.ClickException("No earlier runtime to roll back to.")
        console.print(f"[green]Rolled back[/green] {restored[0]} -> {restored[1]}")
        console.print("Restart arc-llama serve to use it.")

    def _managed_runtimes(cfg: Config) -> list[tuple[str, str, Path]]:
        """Return (tag, backend, install_dir) for direct child folders with a valid marker."""
        root = Path(cfg.paths.state_dir).expanduser() / "runtime"
        if not root.is_dir():
            return []
        found: list[tuple[str, str, Path]] = []
        for install_dir in sorted(root.iterdir()):
            if not install_dir.is_dir() or install_dir.is_symlink() or install_dir.name.startswith("."):
                continue
            marker_path = install_dir / ".arc-llama-runtime.json"
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(marker, dict):
                continue
            tag = str(marker.get("tag") or install_dir.name)
            backend = str(marker.get("backend") or "")
            found.append((tag, backend, install_dir))
        return found

    @runtime_group.command("remove")
    @click.argument("tag")
    @click.option(
        "--backend",
        type=click.Choice(["vulkan", "sycl"]),
        default=None,
        help="Backend of the installed runtime to remove.",
    )
    @click.option("--yes", is_flag=True, help="With bline: don't ask first.")
    @click.pass_context
    def runtime_remove_cmd(ctx: click.Context, tag: str, backend: str | None, yes: bool) -> None:
        """Remove an unused Arc Llama-managed runtime by release tag, or B-Line with "bline"."""
        from arc_llama.runtime_update import (
            RuntimeRemoveError,
            format_size,
            remove_runtime,
            running_server_runtime,
        )

        cfg = load_config(ctx.obj["config_path"])
        if tag == "bline":
            from arc_llama.bline_runtime import BLineError, removable_bytes, remove_bline
            from arc_llama.cli_models import tell_running_server

            size = removable_bytes(cfg)
            if size and not yes:
                click.confirm(f"Remove B-Line, its cache and its downloaded model files ({format_size(size)})?", abort=True)
            try:
                kept = remove_bline(cfg)
            except BLineError as exc:
                raise click.ClickException(str(exc)) from exc
            save_or_die(cfg, ctx.obj["config_path"])
            tell_running_server(cfg)
            for item in kept:
                console.print(f"Still there: {item}", markup=False)
            if kept:
                sys.exit(1)
            console.print(f"[green]Removed[/green] B-Line ({format_size(size)})")
            return
        candidates = [item for item in _managed_runtimes(cfg) if item[0] == tag]
        if backend is not None:
            candidates = [item for item in candidates if item[1] == backend]
        if not candidates:
            suffix = f"/{backend}" if backend else ""
            raise click.ClickException(f"No managed runtime found for {tag}{suffix}.")
        if len(candidates) > 1:
            choices = ", ".join(item[1] or "unknown" for item in candidates)
            raise click.ClickException(
                f"Multiple runtimes found for {tag}: {choices}; pass --backend."
            )
        _selected_tag, _selected_backend, install_dir = candidates[0]
        try:
            running_path = running_server_runtime(cfg)
            result = remove_runtime(cfg, install_dir, running_server_path=running_path)
        except RuntimeRemoveError as exc:
            raise click.ClickException(str(exc)) from exc
        console.print(f"[green]Removed[/green] {result['tag']} ({format_size(result['size_bytes'])})")

    @runtime_group.command("clean")
    @click.option("--dry-run", is_flag=True, help="Show what would be removed without deleting anything.")
    @click.pass_context
    def runtime_clean_cmd(ctx: click.Context, dry_run: bool) -> None:
        """Remove unused Arc Llama-managed runtimes while keeping active ones."""
        from arc_llama.runtime_update import (
            RuntimeRemoveError,
            clean_runtimes,
            format_size,
            running_server_runtime,
        )

        cfg = load_config(ctx.obj["config_path"])
        try:
            running_path = running_server_runtime(cfg)
        except RuntimeRemoveError as exc:
            raise click.ClickException(str(exc)) from exc
        result = clean_runtimes(cfg, running_server_path=running_path, dry_run=dry_run)
        verb = "Would remove" if dry_run else "Removed"
        for item in result["removed"]:
            console.print(f"{verb} {item['tag']} ({format_size(item['size_bytes'])})")
        for item in result["kept"]:
            reasons = ", ".join(item["reasons"])
            console.print(f"[dim]Kept {item['tag']} ({format_size(item['size_bytes'])}) — {reasons}[/dim]")
        for item in result["failed"]:
            console.print(f"[red]Failed to remove {item['tag']}:[/red] {item['error']}")
        if not result["removed"] and not result["failed"]:
            console.print("[green]No unused Arc Llama runtimes to remove.[/green]")
        elif result["removed"]:
            summary = "Would free" if dry_run else "Freed"
            console.print(f"[green]{summary} {format_size(result['freed_bytes'])}.[/green]")
        if result["failed"]:
            sys.exit(1)

    def _install_optimized(ctx, cfg, runtime_version, dest, archive, set_default, force):
        from arc_llama.optimized_runtime import OptimizedRuntimeError, install_optimized_runtime

        source = archive.name if archive else f"release {runtime_version}"
        console.print(f"[bold]Installing Arc Llama Runtime[/bold] ({source}) ...")
        try:
            result = install_optimized_runtime(
                cfg=cfg,
                config_path=ctx.obj["config_path"],
                version=runtime_version,
                archive=archive,
                dest=dest,
                set_default=set_default,
                force=force,
            )
        except OptimizedRuntimeError as e:
            console.print(f"[red]install-runtime failed:[/red] {e}")
            console.print("Stock llama.cpp is unchanged: [bold]arc-llama install-runtime --backend sycl[/bold]")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]install-runtime failed:[/red] {e}")
            sys.exit(1)
        console.print(f"[green]Installed[/green] {result.binary_path}")
        console.print("  signature and checksum verified")
        console.print(f"  llama.cpp base: {result.tag}")
        if result.set_as_default:
            console.print("  [dim]config paths.llama_server updated.[/dim]")
        console.print("  Tuned per-model settings apply automatically; a model's own env still wins.")
        console.print("  A modified build of llama.cpp (MIT). Sponsor the work: https://github.com/sponsors/offbyonebit")
        console.print("\nRestart arc-llama serve to use it.")

    @cli.command("install-runtime")
    @click.option(
        "--engine",
        type=click.Choice(["llama_cpp", "bline"]),
        default="llama_cpp",
        show_default=True,
        help="bline: fetch the B-Line version this Arc Llama is made for, by nxtlvltech (Linux, Docker), "
        "and put its models' files right.",
    )
    @click.option(
        "--backend",
        type=click.Choice(["vulkan", "sycl"]),
        default="vulkan",
        show_default=True,
        help=(
            "Which prebuilt llama-server to fetch. Vulkan is portable (no oneAPI); "
            "SYCL is faster on Arc but needs the oneAPI runtime on Linux."
        ),
    )
    @click.option(
        "--runtime-version",
        "runtime_version",
        default=LLAMA_CPP_BUILD,
        show_default=True,
        help="llama.cpp release tag (e.g. b10092) or 'latest'.",
    )
    @click.option(
        "--dest",
        type=click.Path(path_type=Path),
        default=None,
        help="Install directory (default: <state_dir>/runtime).",
    )
    @click.option(
        "--optimized",
        is_flag=True,
        default=False,
        hidden=True,  # Arc Llama Runtime is not released yet; shown again with its 1.1 launch
        help=(
            "Install Arc Llama Runtime, the optimized llama.cpp build for Intel Arc B-series "
            "(Linux x86-64, oneAPI). Signed closed binaries; verified before install."
        ),
    )
    @click.option(
        "--archive",
        type=click.Path(path_type=Path, exists=True, dir_okay=False),
        default=None,
        hidden=True,
        help="With --optimized: install a downloaded archive (SHA256SUMS and .sig must sit next to it).",
    )
    @click.option(
        "--set-default/--no-set-default",
        default=True,
        help="Write the downloaded binary's path into the config as paths.llama_server.",
    )
    @click.option(
        "--force",
        is_flag=True,
        help="Re-download even if this version is already installed.",
    )
    @click.pass_context
    def install_runtime_cmd(ctx, engine, backend, runtime_version, dest, optimized, archive, set_default, force):
        """Download a prebuilt llama-server so you can skip building llama.cpp.

        Fetches an official ggml-org/llama.cpp release binary for your platform,
        extracts it, verifies its compute backend, and (by default) points the
        config at it. Vulkan works on any Arc card with the Mesa/ANV driver and
        needs no oneAPI install.
        """
        import platform as _platform

        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            TaskProgressColumn,
            TextColumn,
        )

        from arc_llama.runtime import RuntimeInstallError, install_runtime

        cfg = load_config(ctx.obj["config_path"])
        if engine == "bline":
            from arc_llama import bline_runtime
            from arc_llama.cli_models import tell_running_server

            if not bline_runtime.bline_available():
                raise click.ClickException("B-Line only runs on Linux with an Intel card.")
            bline_runtime.refresh_releases(cfg)
            try:
                release = bline_runtime.newest_release(cfg)
                console.print(f"Getting B-Line {release.version}")
                bline_runtime.install_bline(cfg, image=release.image)
            except bline_runtime.BLineError as exc:
                raise click.ClickException(str(exc)) from exc
            cfg = load_config(ctx.obj["config_path"])  # the page may have changed it meanwhile
            cfg.bline.image = release.image
            save_or_die(cfg, ctx.obj["config_path"])
            tell_running_server(cfg)
            console.print(f"[green]Installed[/green] {bline_runtime.BLINE_ATTRIBUTION}")
            wrong = []
            for model in (m for m in cfg.models if m.engine == "bline"):
                entry = bline_runtime.find_bline_model_for_preset(model.bline_preset)
                if entry is not None:
                    console.print(f"Checking the files of {model.name}", markup=False)
                    own = {"model": Path(model.path).expanduser(), "drafter": Path(model.drafter_path).expanduser()}
                    try:
                        bline_runtime.install_bline(cfg, entry, image=release.image, folders=own)
                    except bline_runtime.BLineError as exc:
                        wrong.append(f"{model.name}: {exc}")
            if wrong:
                raise click.ClickException(" ".join(wrong))
            return
        if archive is not None and not optimized:
            console.print("[red]install-runtime failed:[/red] --archive needs --optimized.")
            sys.exit(1)
        if optimized:
            _install_optimized(ctx, cfg, runtime_version, dest, archive, set_default, force)
            return
        console.print(
            f"[bold]Fetching {backend} llama-server[/bold] (llama.cpp {runtime_version}) ..."
        )

        progress = Progress(
            TextColumn("[bold blue]Downloading"),
            BarColumn(),
            DownloadColumn(),
            TaskProgressColumn(),
            console=console,
        )
        state: dict = {"task_id": None}

        def on_progress(done: int, total: int) -> None:
            if state["task_id"] is None:
                state["task_id"] = progress.add_task("download", total=total or 1)
            progress.update(state["task_id"], completed=done)

        try:
            with progress:
                result = install_runtime(
                    backend=backend,
                    version=runtime_version,
                    dest=dest,
                    cfg=cfg,
                    set_default=set_default,
                    config_path=ctx.obj["config_path"],
                    force=force,
                    on_progress=on_progress,
                )
        except RuntimeInstallError as e:
            console.print(f"[red]install-runtime failed:[/red] {e}")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]install-runtime failed:[/red] {e}")
            sys.exit(1)

        console.print(f"[green]Installed[/green] {result.binary_path}")
        console.print(
            f"  backend detected: "
            f"{result.backend.value if result.backend else 'unknown'}"
            f"  (requested: {result.requested_backend})"
        )
        console.print(f"  llama.cpp tag:    {result.tag}")
        if result.set_as_default:
            console.print("  [dim]config paths.llama_server updated.[/dim]")
        from arc_llama.runtime import check_windows_runtime_dlls

        dll_error = check_windows_runtime_dlls(result.binary_path)
        if dll_error:
            console.print(f"  {dll_error}", markup=False, style="red")
            sys.exit(1)
        runtime_hint = None
        if backend == "sycl" and _platform.system() == "Linux":
            import logging

            from arc_llama.platform_checks import sycl_runtime_error_hint
            from arc_llama.server_caps import probe_server_caps

            caps_log = logging.getLogger("arc_llama.server_caps")
            prev_disabled = caps_log.disabled
            caps_log.disabled = True
            try:
                caps = probe_server_caps(
                    str(result.binary_path),
                    oneapi_setvars=getattr(cfg.paths, "oneapi_setvars", None),
                )
            finally:
                caps_log.disabled = prev_disabled
            runtime_hint = sycl_runtime_error_hint(caps.probe_error)
            console.print(
                f"  [yellow]{runtime_hint}[/yellow]" if runtime_hint else
                "  [yellow]SYCL on Linux needs the oneAPI runtime present at run time "
                "(source setvars.sh). Use --backend vulkan if you don't have oneAPI.[/yellow]"
            )
        if not runtime_hint:
            console.print("\nNext: [bold]arc-llama serve[/bold]")

    return {
        "runtime_group": runtime_group,
        "_installed_runtimes": _installed_runtimes,
        "runtime_list_cmd": runtime_list_cmd,
        "runtime_use_cmd": runtime_use_cmd,
        "runtime_update_cmd": runtime_update_cmd,
        "runtime_rollback_cmd": runtime_rollback_cmd,
        "runtime_remove_cmd": runtime_remove_cmd,
        "runtime_clean_cmd": runtime_clean_cmd,
        "install_runtime_cmd": install_runtime_cmd,
    }
