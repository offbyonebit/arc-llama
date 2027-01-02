"""Registration for host diagnostics and support-bundle commands."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.markup import escape

from arc_llama import __version__
from arc_llama.arch import Arch, Backend, aot_arch_for, hardware_support
from arc_llama.binary import detect_backends, detect_llama_server_backend
from arc_llama.config import Config
from arc_llama.detect import (
    WSL_INSTALL_ON_WINDOWS_HINT,
    integrated_gpu_notice,
    is_integrated_gpu,
    is_wsl,
    lspci_intel_gpus,
    only_integrated_gpus,
)
from arc_llama.platform_checks import (
    DoctorReport,
    format_bytes,
    kernel_module_loaded,
    level_zero_loader_present,
    max_memory_bar_bytes,
    mesa_upgrade_steps,
    mesa_version,
    old_mesa_vulkan_warning,
    old_windows_arc_driver_warning,
    oneapi_setvars_path,
    oneapi_setvars_version,
    parse_kernel_version,
    pcie_link_warning,
    rebar_likely_enabled,
    sycl_runtime_error_hint,
    user_in_groups,
)
from arc_llama.runtime import older_runtime_notice
from arc_llama.runtime_pin import LLAMA_CPP_BUILD


def _render_nodes_accessible(dri_dir: Path = Path("/dev/dri")) -> tuple[bool | None, list[str]]:
    """Return ``(accessible, nodes)`` for ``/dev/dri/renderD*``.

    ``None`` means no render nodes exist on disk; ``True`` means at least one
    could be opened read/write (so missing group names don't block GPU access).
    """
    try:
        nodes = sorted(str(p) for p in dri_dir.glob("renderD*"))
    except OSError:
        return None, []
    if not nodes:
        return None, []
    for node in nodes:
        try:
            fd = os.open(node, os.O_RDWR | getattr(os, "O_NONBLOCK", 0))
        except OSError:
            continue
        else:
            os.close(fd)
            return True, nodes
    return False, nodes


def _doctor_json(report: DoctorReport, gpus: list[Any], cfg: Config | None) -> dict[str, Any]:
    from arc_llama.bline_support import collect_bline_secrets
    from arc_llama.issue_report import redact

    sources = [os.environ, *(model.env for model in cfg.models)] if cfg else [os.environ]
    secret_values = {
        value for source in sources for key, value in source.items()
        if re.search(r"key|token|secret|password|credential", key, re.I) and isinstance(value, str) and len(value) >= 8
    }
    secret_values.update(collect_bline_secrets(cfg))
    if cfg:
        secret_values.update(value for value in (cfg.server.admin_token, cfg.file_admin_token)
                             if isinstance(value, str) and value)

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            value = redact(value, extra_secrets=secret_values).replace("$HOME", "~")
            value = re.sub(r"(https?://)[^/@\s]+:[^/@\s]+@", r"\1[REDACTED]@", value)
            for secret in sorted(secret_values, key=len, reverse=True):
                value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {clean(str(key)): clean(item) for key, item in value.items()}
        return value

    data = clean({
        "schema_version": 1,
        "arc_llama_version": __version__,
        "os": platform.platform(),
        "python": platform.python_version(),
        "pinned_runtime_build": LLAMA_CPP_BUILD,
        "gpus": [{"name": g.name, "pci_slot": g.pci_slot, "device_id": f"0x{g.device_id:04x}",
                  "arch": g.arch.value, "driver": g.driver, "vram_mb": g.vram_mb} for g in gpus],
        "checks": [{"name": c.name,
                    "status": "ok" if c.ok is True else "skipped" if c.ok is None else
                        "fail" if c.severity == "fail" else "warn",
                    "message": c.detail, **({"hint": c.hint} if c.hint else {})} for c in report.checks],
    })
    for check in data["checks"]:
        check["message"] = check["message"][:500]
    return data


def register_diagnostic_commands(
    cli: click.Group,
    *,
    console: Console,
    load_config: Any,
    detect_gpus: Any,
    is_windows: Any,
) -> dict[str, Any]:
    """Register system diagnostics and support-bundle commands."""
    # ===========================================================================
    # doctor
    # ===========================================================================

    def _doctor_marker(ok: bool | None, severity: str = "info") -> str:
        if ok is True:
            return "[green]ok[/green]"
        if ok is None:
            return "[dim]?[/dim]"
        if severity == "fail":
            return "[red]FAIL[/red]"
        return "[yellow]warn[/yellow]"

    @cli.command()
    @click.option("--json", "as_json", is_flag=True, help="Print a redacted JSON report for bug reports.")
    @click.pass_context
    def doctor(ctx: click.Context, as_json: bool) -> None:
        """Diagnose the local environment for competitive Arc inference."""
        if as_json:
            # Third-party probes can print directly as well as through Rich.
            with console.capture(), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                report, gpus, cfg = collect_doctor(ctx)
            click.echo(json.dumps(_doctor_json(report, gpus, cfg), ensure_ascii=False))
        else:
            report, _, _ = collect_doctor(ctx)
        if report.failures:
            # Non-zero so scripts/CI can gate on a healthy Arc host.
            sys.exit(2)

    def collect_doctor(ctx: click.Context) -> tuple[DoctorReport, list[Any], Config | None]:
        config_path: Path = ctx.obj["config_path"]
        console.print("[bold]arc-llama doctor[/bold]\n")
        report = DoctorReport()

        cfg: Config | None = None
        cfg_error: str | None = None
        if config_path.exists():
            try:
                cfg = load_config(config_path)
            except Exception as exc:
                cfg_error = str(exc) or exc.__class__.__name__
                console.print(f"  warning: could not read config: {cfg_error}", markup=False, style="red")

        # Kernel + driver (Linux-only diagnostics)
        if is_windows():
            console.print(f"  platform:      Windows {platform.release()}")
            console.print("  [dim]Kernel/driver checks are not available on Windows.[/dim]")
            report.add("gpu_driver", None, "Kernel/driver checks are not available on Windows.")
            report.add("command_sandbox", None, "Landlock is Linux-only.")
        else:
            uname = platform.uname()
            console.print(f"  kernel:        {uname.release}")
            kv = parse_kernel_version(uname.release)
            has_xe = kernel_module_loaded("xe")
            has_i915 = kernel_module_loaded("i915")
            console.print(f"  xe driver:     {'loaded' if has_xe else 'not loaded'}")
            console.print(f"  i915 driver:   {'loaded' if has_i915 else 'not loaded'}")
            if not has_xe and not has_i915:
                report.add(
                    "gpu_driver",
                    False,
                    "neither xe nor i915 module loaded",
                    severity="fail",
                    hint="Install/load the Intel GPU kernel driver for your generation.",
                )
            else:
                report.add(
                    "gpu_driver",
                    True,
                    f"xe={'yes' if has_xe else 'no'} i915={'yes' if has_i915 else 'no'}",
                )

            from arc_llama.agent import landlock

            sandbox = landlock.status()
            console.print(f"  cmd sandbox:   {sandbox} (Landlock ABI {landlock.abi_version()})")
            report.add(
                "command_sandbox",
                sandbox != "unavailable",
                f"built-in agent command sandbox is {sandbox}",
                severity="warn",
                hint="Linux 5.19+ with Landlock enabled confines the built-in agent's commands.",
            )

        # GPU detection (enrich=True so clinfo populates VRAM where xe doesn't via sysfs)
        gpus = detect_gpus(enrich=True)
        if gpus:
            console.print(f"\n  detected {len(gpus)} Intel GPU(s):")
            for g in gpus:
                vram = f"{g.vram_gb} GB" if g.vram_gb else "VRAM unknown"
                console.print(
                    f"    - {g.name} @ {g.pci_slot}  ({g.arch.value}, driver={g.driver or '—'}, {vram})"
                )
                support = hardware_support(g.device_id, g.arch, Backend.SYCL)
                support_marker = (
                    "[green]validated[/green]"
                    if support.status == "validated"
                    else "[yellow]detected[/yellow]"
                )
                console.print(f"        support: {support_marker}  {support.summary}")
                if g.notes:
                    for n in g.notes:
                        console.print(f"        note: {n}")
                if is_windows():
                    if g.arch in (Arch.ALCHEMIST, Arch.BATTLEMAGE):
                        driver_warning = old_windows_arc_driver_warning(g.driver)
                        if driver_warning:
                            report.add(
                                "windows_arc_driver", False, driver_warning, severity="warn",
                                hint="Update the Arc graphics driver from Intel: https://www.intel.com/ArcDrivers",
                            )
                elif sys.platform.startswith("linux"):
                    link_warning = pcie_link_warning(g.pci_slot)
                    if link_warning:
                        report.add(
                            "pcie_link", False, link_warning, severity="warn",
                            hint="The slot is likely chipset-wired or lane-limited; check the board manual and BIOS slot setting. "
                            "If it should run full width, reseat the card. Idle power saving can lower speed, so confirm under load.",
                        )
                # ReBAR aperture — critical for discrete Arc llama.cpp performance.
                # Skip integrated graphics (never by "unknown card").
                if is_integrated_gpu(g.arch, g.pci_slot):
                    console.print(
                        f"        ReBAR:   [dim]skipped (integrated graphics @ {escape(g.pci_slot)})[/dim]"
                    )
                    report.add("rebar", None, f"{g.pci_slot} skipped (integrated graphics)")
                elif not is_windows() and g.sysfs_path:
                    bar = max_memory_bar_bytes(g.sysfs_path)
                    rebar = rebar_likely_enabled(g.sysfs_path, g.vram_mb)
                    bar_txt = format_bytes(bar) if bar is not None else "unknown"
                    if rebar is True:
                        marker = _doctor_marker(True)
                        console.print(f"        ReBAR:   {marker}  largest BAR {bar_txt}")
                        report.add("rebar", True, f"{g.pci_slot} BAR {bar_txt}")
                    elif rebar is False:
                        marker = _doctor_marker(False, "fail")
                        console.print(
                            f"        ReBAR:   {marker}  largest BAR {bar_txt} "
                            f"(need BIOS Resizable BAR / Above 4G Decoding)"
                        )
                        report.add(
                            "rebar",
                            False,
                            f"{g.pci_slot} BAR {bar_txt} — ReBAR looks off",
                            severity="fail",
                            hint="Enable Resizable BAR / Above 4G Decoding in BIOS. "
                            "Without it llama.cpp falls back to slow paths on Arc.",
                        )
                    else:
                        console.print(
                            f"        ReBAR:   {_doctor_marker(None)}  largest BAR {bar_txt}"
                        )
                        report.add("rebar", None, f"{g.pci_slot} BAR {bar_txt}")
                # Battlemage wants a recent kernel
                if g.arch == Arch.BATTLEMAGE and not is_windows():
                    kv = parse_kernel_version()
                    if kv is not None and (kv[0], kv[1]) < (6, 14):
                        report.add(
                            "kernel_bmg",
                            False,
                            f"kernel {kv[0]}.{kv[1]} < 6.14 for Battlemage",
                            severity="warn",
                            hint="Kernel 6.14+ recommended for stable xe on Battlemage.",
                        )
                # AOT build guidance — avoids the ~20s SYCL JIT compile on a
                # first or uncached launch on Battlemage (SYCL's own cache is
                # disabled to dodge a SIGSEGV; compute-runtime's cache stays
                # on). Compute the ocloc -device string
                # from the user's actual detected device ID rather than a static
                # hint, so an A770 owner sees `acm-g10` and a B580 owner sees
                # `bmg-g21`.
                aot = aot_arch_for(g.device_id)
                if aot is not None:
                    console.print(
                        f"        AOT:      [dim]build with "
                        f"-DGGML_SYCL_DEVICE_ARCH={aot} "
                        f"(ocloc -device {aot}) to avoid the ~20s compile on uncached launches[/dim]"
                    )
            if only_integrated_gpus(gpus):
                notice = integrated_gpu_notice(gpus)
                console.print(f"\n  [yellow]{escape(notice)}[/yellow]")
                report.add("gpus", False, notice, severity="warn")
            else:
                report.add("gpus", True, f"{len(gpus)} Intel GPU(s)")
        else:
            console.print("\n  [red]no Intel GPUs detected via sysfs[/red]")
            if is_wsl():
                console.print(f"  [yellow]{WSL_INSTALL_ON_WINDOWS_HINT}[/yellow]")
                report.add(
                    "gpus",
                    False,
                    "no Intel GPUs via sysfs",
                    severity="fail",
                    hint=WSL_INSTALL_ON_WINDOWS_HINT,
                )
            else:
                report.add("gpus", False, "no Intel GPUs via sysfs", severity="fail")
            if not is_windows():
                if shutil.which("lspci") is None:
                    console.print(
                        "    lspci is not installed (install pciutils to double-check PCI devices)."
                    )
                else:
                    raw = lspci_intel_gpus()
                    if raw:
                        console.print("\n  raw lspci output for Intel display devices:")
                        for line in raw.splitlines():
                            console.print(f"    {line}")
                    else:
                        console.print("    lspci shows no Intel display devices either.")

        # External tools
        console.print("\n  external tools:")
        for tool in ("clinfo", "sycl-ls", "vulkaninfo", "intel_gpu_top", "nvtop", "lspci"):
            path = shutil.which(tool)
            console.print(f"    {tool:<14} {path or '— missing —'}")
            report.add(f"tool_{tool}", True if path else None, path or "Optional tool not found")

        uses_sycl = bool(
            cfg is not None
            and any(g.enabled and g.backend == Backend.SYCL.value for g in cfg.gpus)
        )

        # Level Zero loader (required for SYCL)
        console.print("\n  Level Zero:")
        lz_ok, lz_path = level_zero_loader_present()
        if lz_ok:
            console.print(f"    loader:      {_doctor_marker(True)}  {lz_path}")
            report.add("level_zero", True, lz_path)
        elif uses_sycl:
            console.print(
                f"    loader:      {_doctor_marker(False, 'warn')}  not found "
                f"(install intel-level-zero-gpu / compute-runtime for SYCL)"
            )
            report.add(
                "level_zero",
                False,
                "Level Zero loader not found",
                severity="warn",
                hint="Install intel-level-zero-gpu / intel-compute-runtime packages.",
            )
        else:
            console.print(
                "    loader:      [dim]not found (only needed for SYCL)[/dim]"
            )
            report.add(
                "level_zero",
                None,
                "Level Zero loader not found (only needed for SYCL)",
            )

        # Permissions (Linux-only)
        if is_windows():
            console.print("\n  user groups:")
            console.print("    [dim]Group checks are not available on Windows.[/dim]")
            for group in ("render", "video"):
                report.add(f"group_{group}", None, "Group checks are not available on Windows.")
        else:
            console.print("\n  user groups:")
            dri_ok, dri_nodes = _render_nodes_accessible()
            if dri_ok is True:
                console.print(f"    render nodes: {_doctor_marker(True)}  accessible ({', '.join(dri_nodes)})")
            membership = user_in_groups("render", "video")
            for needed, ok in membership.items():
                if not ok and dri_ok is True:
                    console.print(
                        f"    {needed:<14} [dim]not in group (render device already accessible)[/dim]"
                    )
                    report.add(
                        f"group_{needed}",
                        None,
                        f"{needed} (not in group, but /dev/dri/renderD* is accessible)",
                    )
                else:
                    console.print(
                        f"    {needed:<14} {_doctor_marker(ok, 'warn' if not ok else 'info')}"
                    )
                    report.add(
                        f"group_{needed}",
                        ok,
                        needed,
                        severity="warn" if not ok else "info",
                        hint=("sudo usermod -aG render,video $USER && re-login" if not ok else ""),
                    )
            if not all(membership.values()) and dri_ok is not True:
                console.print(
                    "    [yellow]→ add yourself with `sudo usermod -aG render,video $USER` "
                    "and re-login.[/yellow]"
                )

        llama_server: Path | None = None
        backends: set[Backend] = set()
        primary: Backend | None = None
        sycl_hint: str | None = None
        if cfg is not None and cfg.paths.llama_server:
            llama_server = Path(shutil.which(cfg.paths.llama_server) or cfg.paths.llama_server).expanduser()
            if llama_server.exists():
                backends = detect_backends(llama_server)
                primary = detect_llama_server_backend(llama_server)
                if Backend.SYCL in backends:
                    from arc_llama.server_caps import probe_server_caps

                    caps = probe_server_caps(
                        str(llama_server),
                        oneapi_setvars=getattr(cfg.paths, "oneapi_setvars", None),
                    )
                    sycl_hint = sycl_runtime_error_hint(caps.probe_error)

        # oneAPI
        console.print("\n  oneAPI:")
        configured = Path(cfg.paths.oneapi_setvars).expanduser() if cfg is not None and cfg.paths.oneapi_setvars else None
        setvars = configured if configured is not None and configured.exists() else oneapi_setvars_path()
        if setvars is not None:
            setvars_version = oneapi_setvars_version(setvars)
            if sycl_hint and (setvars_version is None or setvars_version < (2026, 2)):
                found = f"{setvars_version[0]}.{setvars_version[1]}" if setvars_version else "version unknown"
                detail = f"{setvars} ({found}; installed runtime needs oneAPI 2026.2)"
                console.print(f"    setvars:     {_doctor_marker(False, 'warn')}  {escape(detail)}")
                report.add("oneapi_setvars", False, detail, severity="warn", hint=sycl_hint)
            else:
                console.print(f"    setvars:     {_doctor_marker(True)}  {setvars}")
                report.add("oneapi_setvars", True, str(setvars))
        elif uses_sycl:
            console.print(
                f"    setvars:     {_doctor_marker(False, 'warn')}  not found — "
                f"install Intel oneAPI Base Toolkit if building llama.cpp from source"
            )
            report.add(
                "oneapi_setvars",
                False,
                "setvars not found",
                severity="warn",
                hint="Install Intel oneAPI Base Toolkit to build a SYCL llama-server.",
            )
        else:
            console.print(
                "    setvars:     [dim]not found (only needed for SYCL)[/dim]"
            )
            report.add(
                "oneapi_setvars",
                None,
                "setvars not found (only needed for SYCL)",
            )

        # llama-server binary
        console.print("\n  llama-server binary:")
        if cfg is not None and llama_server is not None:
            if llama_server.exists():
                if is_windows() and cfg.paths.llama_server:
                    from arc_llama.runtime import VC_REDIST_URL, check_windows_runtime_dlls

                    dll_error = check_windows_runtime_dlls(llama_server)
                    if dll_error:
                        console.print(f"    {dll_error}", markup=False, style="red")
                        report.add(
                            "windows_vc_redist",
                            False,
                            dll_error,
                            severity="fail",
                            hint=VC_REDIST_URL,
                        )
                backend_list = (
                    ", ".join(sorted(b.value for b in backends)) if backends else "unknown"
                )
                console.print(f"    path:        {llama_server}")
                console.print(f"    backends:    {backend_list}")
                if sycl_hint:
                    report.add("sycl_runtime", False, "SYCL runtime ABI mismatch", severity="fail", hint=sycl_hint)
                from arc_llama.known_bad_runtimes import installed_runtime_warning

                warning = installed_runtime_warning(llama_server, "windows" if is_windows() else "linux",
                                                    primary.value if primary else None)
                if warning:
                    console.print(f"    [yellow]known-bad: {warning}[/yellow]")
                    report.add("known_bad_runtime", False, warning, severity="warn",
                               hint="Use arc-llama runtime rollback or select a known-good build.")
                if primary is None:
                    report.add(
                        "llama_server",
                        False,
                        "binary present but no SYCL/Vulkan markers",
                        severity="fail",
                        hint="Rebuild llama-server with GGML_SYCL=ON (or Vulkan).",
                    )
                else:
                    report.add("llama_server", True, backend_list)
                if cfg.gpus:
                    for gpu_cfg in cfg.gpus:
                        if not gpu_cfg.enabled:
                            continue
                        want = gpu_cfg.backend
                        have = {b.value for b in backends}
                        if have and want not in have:
                            console.print(
                                f"    [yellow]→ GPU {gpu_cfg.pci_slot} wants "
                                f"'{want}' but binary has [{backend_list}].[/yellow]"
                            )
                            report.add(
                                f"backend_match_{gpu_cfg.pci_slot}",
                                False,
                                f"config={want} binary=[{backend_list}]",
                                severity="warn",
                            )
            else:
                console.print(f"    [yellow]not found[/yellow] at {llama_server}")
                console.print(
                    "    [yellow]→ run [bold]arc-llama install-runtime[/bold] to download "
                    "a portable Vulkan build.[/yellow]"
                )
                report.add(
                    "llama_server",
                    False,
                    f"missing at {llama_server}",
                    severity="fail",
                    hint="Run arc-llama install-runtime, or point paths.llama_server at a build.",
                )
        else:
            console.print("    [dim]no config loaded (run arc-llama init or arc-llama start first)[/dim]")
            report.add("llama_server", None, "No config loaded")

        runtime_notice = older_runtime_notice(cfg.paths.llama_server) if cfg is not None else None
        if runtime_notice:
            report.add("llama_server_version", False, runtime_notice, severity="warn")

        # Mesa: old releases make Vulkan on Linux much slower (no-op on Windows).
        if cfg is not None and any(g.enabled and g.backend == Backend.VULKAN.value for g in cfg.gpus):
            mesa_warning = old_mesa_vulkan_warning(mesa_version())
            if mesa_warning:
                report.add(
                    "mesa_vulkan",
                    False,
                    mesa_warning,
                    severity="warn",
                    hint="\n".join(mesa_upgrade_steps()),
                )

        # Config
        if cfg is not None:
            from arc_llama.runtime_correctness import read_checks

            for name, record in read_checks(cfg).items():
                model_cfg = next((m for m in cfg.models if m.name == name), None)
                if record.get("status") == "warning" and model_cfg is not None:
                    is_bline = model_cfg.engine == "bline" or record.get("engine") == "bline"
                    detail = f"{name} on {record.get('build', 'build not reported')}: {record.get('detail', '')}"
                    if record.get("kind") == "new_model":
                        hint = "Model remains available."
                    elif is_bline:
                        hint = "Model remains available. Consider updating or reinstalling B-Line."
                    else:
                        hint = "Model remains available. Consider arc-llama runtime rollback."
                    console.print(f"    [yellow]runtime self-check: {escape(detail)}[/yellow]")
                    report.add(f"runtime_correctness_{name}", False, detail, severity="warn", hint=hint)
            if not is_windows() and (cfg.bline.image or any(m.engine == "bline" for m in cfg.models)):
                from arc_llama.bline_runtime import bline_kernel_status

                k_status, k_msg = bline_kernel_status()
                if k_status == "warning":
                    console.print(f"    [yellow]B-Line kernel: {escape(k_msg)}[/yellow]")
                    report.add(
                        "bline_kernel",
                        False,
                        k_msg,
                        severity="warn",
                        hint="Move off Linux kernel 7.0 (for example to Linux 7.3.8 or newer).",
                    )

        console.print("\n  config:")
        if cfg is not None:
            console.print(f"    [green]found[/green] at {config_path}")
            report.add("config", True, f"found at {config_path}")
            if cfg.gpus:
                console.print("    GPUs in config:")
                for gpu_cfg in cfg.gpus:
                    status = "enabled" if gpu_cfg.enabled else "disabled"
                    console.print(
                        f"      - {gpu_cfg.pci_slot}  {gpu_cfg.name or gpu_cfg.arch}  "
                        f"backend={gpu_cfg.backend}  [{status}]"
                    )
        elif cfg_error is not None:
            console.print(f"    invalid/unreadable at {config_path}: {cfg_error}", markup=False, style="red")
            report.add(
                "config",
                False,
                f"invalid/unreadable at {config_path}: {cfg_error}",
                severity="fail",
                hint=f"Fix or restore {config_path}.",
            )
        else:
            console.print(
                f"    [yellow]missing[/yellow] at {config_path} — run [bold]arc-llama init[/bold]."
            )
            report.add(
                "config",
                False,
                f"missing at {config_path}",
                severity="warn",
                hint="Run arc-llama init.",
            )

        # Plugins: import each without registering routes, so a broken add-on is
        # reported here instead of surfacing only in the serve log.
        from arc_llama.plugin_api import PLUGIN_API_VERSION
        from arc_llama.plugins import plugin_health

        console.print(f"\n  plugins (API {PLUGIN_API_VERSION}):")
        health = plugin_health()
        if not health:
            console.print("    [dim]none installed[/dim]")
        for entry in health:
            ok = entry["status"] in ("loaded", "disabled")
            version = f" v{entry['version']}" if entry.get("version") else ""
            console.print(
                f"    {entry['name']:<14} {_doctor_marker(ok, 'warn')}  {entry['status']}{version}"
            )
            if entry.get("error"):
                console.print(f"        {entry['error']}")
            if not ok:
                report.add(
                    f"plugin_{entry['name']}",
                    False,
                    f"{entry['status']}: {entry.get('error', '')}",
                    severity="warn",
                    hint="Update or uninstall the plugin, or exclude it with ARC_LLAMA_PLUGINS.",
                )
            else:
                report.add(f"plugin_{entry['name']}", True, f"{entry['status']}{version}")

        # Summary of competitive-inference gates
        if cfg is not None:
            from arc_llama.update_notice import cached_notice

            update = cached_notice(cfg)
            if update:
                console.print(f"\n  update: Arc Llama {update['latest']} available — {update['command']}")

        fails = report.failures
        warns = report.warnings
        console.print("\n  [bold]competitive-inference gates[/bold]")
        if not fails and not warns:
            console.print("    [green]all checked gates look good[/green]")
        else:
            for c in fails + warns:
                console.print(f"    {_doctor_marker(c.ok, c.severity)}  {c.name}: {escape(c.detail)}")
                if c.hint:
                    console.print(f"        → {escape(c.hint)}")
        return report, gpus, cfg

    @cli.command("report")
    @click.option(
        "--discussion",
        is_flag=True,
        help="Start a GitHub Discussion instead of an issue.",
    )
    @click.option("--title", default="", help="Short summary of the problem.")
    @click.option("--model", "model_name", default=None, help="Include logs and version for this model.")
    @click.option(
        "--no-open",
        is_flag=True,
        help="Print the link instead of opening a browser.",
    )
    @click.option(
        "--text",
        "as_text",
        is_flag=True,
        help="Print a plain hardware report to paste anywhere instead of opening GitHub.",
    )
    @click.pass_context
    def report_cmd(
        ctx: click.Context,
        discussion: bool,
        title: str,
        model_name: str | None,
        no_open: bool,
        as_text: bool,
    ) -> None:
        """Open a prefilled GitHub problem report in your browser.

        Version, OS, Python, GPU, driver stack, Mesa, RAM, the device
        llama-server would use, and the end of the newest engine log are
        filled in after removing home paths, private addresses, and tokens.
        Nothing is sent until you review it and submit it on GitHub.
        """
        import webbrowser

        from arc_llama.issue_report import build_report_link, collect_context, hardware_lines

        config_path: Path = ctx.obj["config_path"]
        try:
            cfg = load_config(config_path) if config_path.exists() else None
        except Exception:
            cfg = None
        try:
            gpus = detect_gpus(enrich=False)
        except Exception:
            gpus = []
        context = collect_context(
            cfg,
            detected_gpus=gpus,
            model=model_name,
            run_bline_doctor=True,
        )
        context.hardware = hardware_lines(cfg)
        if as_text:
            click.echo(context.environment_text())
            click.echo(context.gpu_text())
            return
        link = build_report_link(context, kind="discussion" if discussion else "issue", title=title)
        if context.routing_lines:
            for line in context.routing_lines:
                console.print(f"[dim]{escape(line)}[/dim]")
        if link.trimmed:
            console.print(
                f"[dim]Kept the last {link.log_lines_included} log lines so the link "
                "stays short. Attach `arc-llama support-bundle` for more.[/dim]"
            )
        opened = False
        if not no_open:
            try:
                opened = webbrowser.open(link.url, new=2)
            except Exception:
                opened = False
        if opened:
            console.print("[green]Opened a prefilled report in your browser.[/green]")
            console.print("[dim]Review every field before you submit it on GitHub.[/dim]")
        else:
            console.print("Open this link to review and submit your report:")
            click.echo(link.url)

    @cli.command("support-bundle")
    @click.option(
        "--output",
        type=click.Path(path_type=Path, dir_okay=False),
        default=None,
        help="Output zip path (default: ./arc-llama-support-bundle-<timestamp>.zip).",
    )
    @click.pass_context
    def support_bundle_cmd(ctx: click.Context, output: Path | None) -> None:
        """Write a redacted diagnostic bundle for troubleshooting."""
        from datetime import datetime, timezone

        from arc_llama.support_bundle import create_support_bundle

        config_path: Path = ctx.obj["config_path"]
        doctor_report: dict[str, Any] | None = None
        cfg: Config | None = None
        gpus: list[Any] = []
        try:
            with console.capture(), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                report, gpus, cfg = collect_doctor(ctx)
            doctor_report = _doctor_json(report, gpus, cfg)
        except Exception:
            try:
                cfg = load_config(config_path) if config_path.exists() else None
            except Exception:
                cfg = None
            try:
                gpus = detect_gpus(enrich=True)
            except Exception:
                gpus = []
        if output is not None:
            destination = output
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            destination = Path.cwd() / f"arc-llama-support-bundle-{stamp}.zip"
            suffix = 2
            while destination.exists():
                destination = Path.cwd() / f"arc-llama-support-bundle-{stamp}-{suffix}.zip"
                suffix += 1
        try:
            bundle = create_support_bundle(
                destination,
                config_path=config_path,
                cfg=cfg,
                gpus=gpus,
                doctor_report=doctor_report,
            )
        except FileExistsError as exc:
            raise click.ClickException(f"Output already exists: {destination}") from exc
        except OSError as exc:
            raise click.ClickException(f"Could not write support bundle: {exc}") from exc
        console.print(f"[green]Wrote support bundle[/green] {bundle}")
        console.print("[dim]Review the archive before sharing it.[/dim]")

    return {
        "_doctor_marker": _doctor_marker,
        "doctor": doctor,
        "support_bundle_cmd": support_bundle_cmd,
        "report_cmd": report_cmd,
    }
