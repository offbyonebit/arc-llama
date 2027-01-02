"""Registration for model catalog and local model file commands."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from arc_llama.arch import Backend
from arc_llama.binary import detect_llama_server_backend
from arc_llama.cli_support import local_server_url, unknown_model_message
from arc_llama.config import (
    Config,
    GPUConfig,
    ModelConfig,
    read_config_file,
)
from arc_llama.gguf_meta import (
    estimate_weight_vram_bytes,
    gguf_weight_bytes,
    kv_bytes_per_token_f16,
    missing_shards,
    trained_context_length,
)
from arc_llama.launcher import default_stop_grace
from arc_llama.models import parse_hf_spec, scan_models
from arc_llama.recipes import KV_PER_TOKEN_F16_BYTES, KVCacheType, estimate_kv_bytes, suggest_ctx
from arc_llama.router import estimate_model_vram_quick_mb
from arc_llama.runtime_pin import LLAMA_CPP_BUILD


def tell_running_server(cfg: Config) -> None:
    """Best effort: a running server takes a new model, or another B-Line version, without a restart."""
    from arc_llama.http_client import sync_http_client
    from arc_llama.integration import client_host

    headers = {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
    url = f"http://{client_host(cfg.server.host)}:{cfg.server.port}/admin/models/reload"
    try:
        with sync_http_client(url, timeout=2.0) as client:
            client.post(url, headers=headers).raise_for_status()
    except Exception:
        pass  # not running (it reads config.toml at start) or started with other host/port/token


def register_model_commands(
    cli: click.Group,
    *,
    console: Console,
    load_config: Any,
    save_or_die: Any,
    add_local_model: Any,
    installed_runtimes: Any,
    download_from_hf: Any,
    detect_gpus: Any,
    do_scan: Any,
    print_gpu_table: Any,
    httpx_module: Any,
) -> dict[str, Any]:
    """Register GPU and model catalog commands, returning legacy CLI exports."""
    # ===========================================================================
    # gpus
    # ===========================================================================

    @cli.command("gpus")
    @click.option(
        "--refresh",
        is_flag=True,
        help="Update configured GPUs to match detected hardware without losing model settings.",
    )
    @click.pass_context
    def gpus_cmd(ctx: click.Context, refresh: bool) -> None:
        """List detected Intel GPUs."""
        gpus = detect_gpus()
        if not gpus:
            console.print("[red]No Intel GPUs detected.[/red]")
            sys.exit(2)
        if refresh:
            from arc_llama.config import init_config_from_detection
            from arc_llama.gpu_refresh import refresh_config_gpus

            config_path = ctx.obj["config_path"]
            cfg = load_config(config_path)
            if not cfg.gpus:
                cfg.gpus = init_config_from_detection(gpus).gpus
                save_or_die(cfg, config_path)
                print_gpu_table(gpus)
                console.print(f"Saved {len(cfg.gpus)} detected GPU(s) to {config_path}.", markup=False)
                return
            report = refresh_config_gpus(cfg, gpus)
            if report.has_changes or report.backfilled_device_ids:
                save_or_die(cfg, config_path)
            print_gpu_table(gpus)
            if report.has_changes:
                for line in report.summary_lines():
                    console.print(line, markup=False)
            elif report.backfilled_device_ids:
                console.print("Configured GPUs match detected hardware (saved PCI device IDs).")
            else:
                console.print("Configured GPUs already match detected hardware.")
            return
        print_gpu_table(gpus)

    def _print_gpu_table(gpus) -> None:
        table = Table(title="Intel GPUs")
        table.add_column("PCI slot")
        table.add_column("Arch")
        table.add_column("Name")
        table.add_column("Driver")
        table.add_column("DRM card")
        table.add_column("VRAM")
        for g in gpus:
            vram = f"{g.vram_gb} GB" if g.vram_gb else "?"
            table.add_row(
                g.pci_slot,
                g.arch.value,
                g.name,
                g.driver or "—",
                g.drm_card or "—",
                vram,
            )
        console.print(table)

    # ===========================================================================
    # stop
    # ===========================================================================

    @cli.command("stop")
    @click.argument("name", required=False)
    @click.option(
        "--force",
        is_flag=True,
        help="Stop even if a model is still answering a request.",
    )
    @click.option(
        "--server",
        "server_url",
        default=None,
        help="Base URL of the running `arc-llama serve` (default: ARC_LLAMA_PORT, then the config).",
    )
    @click.pass_context
    def stop_models(
        ctx: click.Context, name: str | None, force: bool, server_url: str | None
    ) -> None:
        """Unload NAME (or every model) from the running server so the GPU is free.

        The server itself keeps running; the next request loads a model again.
        Ctrl+C in the window running `arc-llama serve` shuts the server down.
        """
        cfg = load_config(ctx.obj["config_path"])
        base = local_server_url(cfg, server_url)
        path = f"/admin/stop/{name}" if name else "/admin/stop-all"
        headers = {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
        from arc_llama.http_client import sync_http_client

        try:
            with sync_http_client(
                base,
                # The server may wait out its stop grace twice (signal, then
                # force kill), so outlast that instead of giving up first.
                timeout=httpx_module.Timeout(2 * default_stop_grace() + 30.0, connect=5.0),
                httpx_module=httpx_module,
            ) as client:
                r = client.post(
                    base + path,
                    params={"force": "true"} if force else None,
                    headers=headers,
                )
        except httpx_module.ReadTimeout:
            console.print(
                f"[yellow]The server at {base} is still stopping the model.[/yellow] "
                "Run `arc-llama list` in a minute to check."
            )
            sys.exit(1)
        except Exception:
            console.print(
                f"[dim]No arc-llama server answered at {base}, "
                "so nothing is loaded. Nothing to stop.[/dim]"
            )
            return
        if r.status_code in (401, 403):
            console.print(
                "[red]The server refused the admin token in your config.[/red] "
                "Was it started with a different --admin-token?"
            )
            sys.exit(1)
        if r.status_code >= 400:
            try:
                body = r.json()
            except Exception:
                body = {}
            error = body.get("error") if isinstance(body.get("error"), dict) else {}
            detail = body.get("detail") or error.get("message") or r.text
            console.print(f"[red]Could not stop:[/red] {detail}")
            if error.get("category") == "model_busy" or r.status_code == 409:
                console.print("[dim]A request is still running. Use --force to stop anyway.[/dim]")
            sys.exit(1)
        data = r.json()
        if name:
            if data.get("was_running"):
                console.print(f"[green]Stopped {name}.[/green]")
            else:
                console.print(f"[dim]{name} wasn't loaded. Nothing to stop.[/dim]")
        else:
            count = int(data.get("stopped", 0))
            if count:
                console.print(f"[green]Stopped {count} model(s). The GPU is free.[/green]")
            else:
                console.print("[dim]No model was loaded. Nothing to stop.[/dim]")

    # ===========================================================================
    # list
    # ===========================================================================

    @cli.command("list")
    @click.option(
        "--server",
        "server_url",
        default=None,
        help="Base URL of the running `arc-llama serve` (default: ARC_LLAMA_PORT, then the config).",
    )
    @click.pass_context
    def list_models(ctx: click.Context, server_url: str | None) -> None:
        """List registered models and which one is currently loaded."""
        cfg = load_config(ctx.obj["config_path"])
        if not cfg.models:
            console.print(
                "[yellow]No models registered. Run [bold]arc-llama start[/bold] for guided setup, or [bold]arc-llama add[/bold].[/yellow]"
            )
            return

        loaded: set[str] = set()
        status_connected = False
        status_url = local_server_url(cfg, server_url) + "/admin/status"
        headers = {}
        if cfg.server.admin_token:
            headers["Authorization"] = f"Bearer {cfg.server.admin_token}"
        from arc_llama.http_client import sync_http_client

        try:
            with sync_http_client(
                status_url, timeout=2.0, httpx_module=httpx_module
            ) as client:
                r = client.get(status_url, headers=headers)
            r.raise_for_status()
            loaded = {m["name"] for m in r.json().get("models", []) if m.get("loaded")}
            status_connected = True
        except Exception:
            # Server not running; fall back to config-only listing.
            pass

        table = Table(title="Models")
        table.add_column("Name")
        table.add_column("Status")
        table.add_column("GPU")
        table.add_column("Backend")
        table.add_column("Port")
        table.add_column("ctx")
        table.add_column("KV")
        table.add_column("Spec")
        table.add_column("Path")
        for m in cfg.models:
            recipe = m.recipe or {}
            kv = f"{recipe.get('cache_type_k', 'f16')}/{recipe.get('cache_type_v', 'f16')}"
            spec = recipe.get("spec_type", "—")
            if recipe.get("ubatch_size"):
                spec += f" (ub={recipe['ubatch_size']})"
            gpu_cfg = cfg.find_gpu(m.gpu_pci_slot)
            backend = gpu_cfg.backend if gpu_cfg else "?"
            status = "[green]loaded[/green]" if m.name in loaded else "[dim]idle[/dim]"
            table.add_row(
                m.name,
                status,
                m.gpu_pci_slot,
                backend,
                str(m.port),
                str(recipe.get("ctx", "?")),
                kv,
                spec,
                m.path,
            )
        console.print(table)
        if not status_connected and cfg.server.host and cfg.server.port:
            console.print(
                f"[dim]Status not available from {status_url}; server may not be running.[/dim]"
            )

    # ===========================================================================
    # context
    # ===========================================================================

    @cli.command("context")
    @click.argument("model")
    @click.option("--json", "as_json", is_flag=True, help="Print the context report as JSON.")
    @click.option(
        "--n-cpu-moe",
        type=click.IntRange(min=0),
        default=None,
        help="Preview N expert layers on CPU (default: the model recipe).",
    )
    @click.pass_context
    def context_cmd(
        ctx: click.Context, model: str, as_json: bool, n_cpu_moe: int | None
    ) -> None:
        """Estimate MODEL's KV cost and the context that fits its configured GPU."""
        # The normal loader persists a missing admin token; this report must not.
        cfg = Config()
        config_path: Path = ctx.obj["config_path"]
        if config_path.exists():
            from arc_llama.config import _build_dataclass, _entry_label

            raw = read_config_file(config_path)
            cfg = Config(
                models=[
                    _build_dataclass(ModelConfig, m, _entry_label("models", m, i), config_path)
                    for i, m in enumerate(raw.get("models", []), start=1)
                ],
                gpus=[
                    _build_dataclass(GPUConfig, g, _entry_label("gpus", g, i), config_path)
                    for i, g in enumerate(raw.get("gpus", []), start=1)
                ],
            )
        selected = cfg.find_model(model)
        if selected is None:
            raise click.ClickException(f"Unknown model: {model}")
        from arc_llama.engines import engine_capabilities

        engine_caps = engine_capabilities(selected)
        if not engine_caps.supports_context_estimate:
            raise click.ClickException(engine_caps.settings_reason)
        missing = missing_shards(Path(selected.path).expanduser())
        if missing:
            raise click.ClickException(
                f"Model file missing: {missing[0]}. "
                "Re-download it or remove the model with arc-llama remove."
            )
        recipe = selected.recipe or {}
        configured_ctx = int(recipe.get("ctx", 8192))
        configured_kv = KVCacheType(recipe.get("cache_type_k", "f16"))
        parallel = max(1, int(recipe.get("parallel") or 1))
        if n_cpu_moe is None:
            n_cpu_moe = max(0, int(recipe.get("n_cpu_moe") or 0))
        weights_offloaded_mib: float | None = 0
        if n_cpu_moe > 0:
            full_weights = estimate_weight_vram_bytes(selected.path)
            weight_bytes = estimate_weight_vram_bytes(selected.path, n_cpu_moe=n_cpu_moe)
            weights_offloaded_mib = (
                (full_weights - weight_bytes) / 1_048_576
                if full_weights is not None and weight_bytes is not None
                else None
            )
        else:
            weight_bytes = gguf_weight_bytes(selected.path)
        f16_per_token = kv_bytes_per_token_f16(selected.path)
        source = "gguf_metadata" if f16_per_token is not None else "family_estimate"
        if f16_per_token is None:
            f16_per_token = KV_PER_TOKEN_F16_BYTES.get(
                selected.kv_class, KV_PER_TOKEN_F16_BYTES["default"]
            )
        trained_ctx = trained_context_length(selected.path)
        gpu = cfg.find_gpu(selected.gpu_pci_slot)
        vram_mb = gpu.vram_mb if gpu else None
        max_ctx: dict[str, int] | None = None
        if vram_mb and weight_bytes is not None:
            model_file_mb = (weight_bytes + 1_048_575) // 1_048_576
            max_ctx = {
                kv.value: suggest_ctx(
                    vram_mb=vram_mb,
                    model_file_mb=model_file_mb,
                    kv_type=kv,
                    kv_class=selected.kv_class,
                    parallel=parallel,
                    ctx_cap=trained_ctx if trained_ctx is not None else 262144,
                    trained_ctx=trained_ctx,
                    f16_bytes_per_token=f16_per_token,
                )
                for kv in (KVCacheType.Q8_0, KVCacheType.Q4_0)
            }
        report: dict[str, Any] = {
            "model": selected.name,
            "kv_source": source,
            "kv_class": selected.kv_class,
            "kv_kib_per_token": {
                kv.value: estimate_kv_bytes(1, kv, selected.kv_class, f16_per_token) / 1024
                for kv in (KVCacheType.F16, KVCacheType.Q8_0, KVCacheType.Q4_0)
            },
            "configured_ctx": configured_ctx,
            "configured_kv_type": configured_kv.value,
            "configured_kv_mib": estimate_kv_bytes(
                configured_ctx, configured_kv, selected.kv_class, f16_per_token
            ) / 1_048_576,
            "parallel": parallel,
            "n_cpu_moe": n_cpu_moe,
            "weights_offloaded_mib": weights_offloaded_mib,
            "trained_ctx": trained_ctx,
            "estimated_vram_mb": estimate_model_vram_quick_mb(
                replace(selected, recipe={**recipe, "n_cpu_moe": n_cpu_moe})
            ),
            "gpu_vram_mb": vram_mb,
            "estimated_max_ctx": max_ctx,
        }
        if as_json:
            click.echo(json.dumps(report))
            return
        click.echo(f"Model: {selected.name}")
        click.echo(f"KV source: {source} (family: {selected.kv_class})")
        for kv_type, kib in report["kv_kib_per_token"].items():
            click.echo(f"KV per token ({kv_type}): {kib:g} KiB")
        click.echo(f"Configured context: {configured_ctx}; KV type: {configured_kv.value}")
        click.echo(f"KV at configured context: {report['configured_kv_mib']:g} MiB")
        click.echo(f"Parallel: {parallel}; trained context: {trained_ctx or 'unknown'}")
        if weights_offloaded_mib is None:
            click.echo(f"Expert layers on CPU: {n_cpu_moe} (offload size unknown)")
        else:
            click.echo(
                f"Expert layers on CPU: {n_cpu_moe} (frees {weights_offloaded_mib:g} MiB)"
            )
            if n_cpu_moe > 0 and weights_offloaded_mib == 0:
                click.echo("--n-cpu-moe has no effect on this model.")
        estimate = report["estimated_vram_mb"]
        click.echo(f"VRAM estimate: {str(estimate) + ' MiB' if estimate is not None else 'unknown'}")
        click.echo(f"Card VRAM: {str(vram_mb) + ' MiB' if vram_mb else 'unknown'}")
        if max_ctx is not None:
            for kv_type, tokens in max_ctx.items():
                click.echo(f"Largest context that fits ({kv_type}, estimate): {tokens}")

    # ===========================================================================
    # add
    # ===========================================================================

    @cli.command("import")
    @click.option("--from", "source", type=click.Choice(["ollama", "lmstudio"]), required=True, help="App to import models from.")
    @click.option("--root", type=click.Path(path_type=Path, exists=True, file_okay=False), default=None,
                  help="Override the other app's models folder.")
    @click.option("--dry-run", is_flag=True, help="List candidates without changing config or files.")
    @click.option("--gpu", default=None, help="Configured GPU PCI slot (default: first enabled GPU).")
    @click.pass_context
    def import_models_cmd(ctx: click.Context, source: str, root: Path | None, dry_run: bool, gpu: str | None) -> None:
        """Import other apps' GGUFs without downloading or copying weights."""
        from arc_llama.model_import import discover, import_models

        candidates, skipped = discover(source, [root] if root else None)
        for reason in skipped:
            console.print(f"Skipped: {reason}", markup=False)
        for candidate in candidates:
            console.print(f"{'Would import' if dry_run else 'Found'}: {candidate.name} -> {candidate.path}", markup=False)
        if dry_run:
            console.print(f"Dry run: {len(candidates)} candidate(s); no config or file changes.")
            return
        if not candidates:
            hint = " If your models are in another folder, pass --root PATH." if root is None else ""
            console.print(f"No importable GGUF models found.{hint}")
            return
        path = ctx.obj["config_path"]
        cfg = load_config(path)
        try:
            added = import_models(cfg, source, candidates, gpu)
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        save_or_die(cfg, path)
        for model in added:
            console.print(f"Imported: {model.name} -> {model.path}", markup=False)
        console.print(f"Added {len(added)} model(s); existing entries reused. Imported files are protected from library deletion.")

    def _unload_gpu_on_running_server(cfg: Config, pci_slot: str) -> None:
        from urllib.parse import quote

        import httpx

        from arc_llama import bline_runtime as bline
        from arc_llama.gpu_ownership import _pci_slot
        from arc_llama.http_client import sync_http_client
        from arc_llama.launcher import resolve_split_gpus
        from arc_llama.network_info import own_url

        base_url = own_url(cfg.server).rstrip("/")
        headers = (
            {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
        )
        with sync_http_client(base_url, timeout=5.0, headers=headers) as client:
            try:
                status_resp = client.get(f"{base_url}/admin/status")
                if status_resp.status_code != 200:
                    return
                status_payload = status_resp.json()
            except (httpx.HTTPError, ValueError):
                return
            if not isinstance(status_payload, dict):
                return
            models = status_payload.get("models", [])
            if not isinstance(models, list):
                return
            target = _pci_slot(pci_slot)
            to_stop: list[str] = []
            for m in models:
                if not isinstance(m, dict):
                    continue
                if not (m.get("loaded") or m.get("state") in {"loading", "draining"}):
                    continue
                raw_name = m.get("name")
                if not raw_name:
                    continue
                model_name = str(raw_name)
                slots: set[str] = set()
                if m.get("gpu_pci_slot"):
                    slots.add(_pci_slot(str(m.get("gpu_pci_slot"))))
                cfg_model = next((item for item in cfg.models if item.name == model_name), None)
                if cfg_model is not None:
                    for g in resolve_split_gpus(cfg, cfg_model) or []:
                        if g.pci_slot:
                            slots.add(_pci_slot(g.pci_slot))
                    if cfg_model.gpu_pci_slot:
                        slots.add(_pci_slot(cfg_model.gpu_pci_slot))
                if target in slots:
                    to_stop.append(model_name)
            for model_name in to_stop:
                try:
                    stop_resp = client.post(
                        f"{base_url}/admin/stop/{quote(model_name, safe='')}",
                        timeout=65.0,
                    )
                except httpx.HTTPError as exc:
                    raise bline.BLineError(
                        f"Could not stop {model_name} on GPU {pci_slot}: {exc}"
                    ) from exc
                if stop_resp.status_code != 200:
                    detail = ""
                    try:
                        payload = stop_resp.json()
                        if isinstance(payload, dict):
                            raw_detail = payload.get("detail")
                            error_obj = payload.get("error")
                            if isinstance(raw_detail, str) and raw_detail.strip():
                                detail = raw_detail.strip()
                            elif isinstance(error_obj, dict) and isinstance(error_obj.get("message"), str):
                                detail = error_obj["message"].strip()
                    except ValueError:
                        detail = stop_resp.text.strip()
                    if stop_resp.status_code == 409:
                        raise bline.BLineError(
                            detail or f"Model {model_name} is busy and could not be stopped."
                        )
                    raise bline.BLineError(
                        detail
                        or f"Could not stop {model_name} on GPU {pci_slot} (HTTP {stop_resp.status_code})."
                    )

    def _add_bline(
        cfg: Config, cfg_path: Path, source: str, name: str | None, drafter: Path | None,
        gpu: GPUConfig | None, port: int | None, *, dry_run: bool, yes: bool,
    ) -> None:
        from arc_llama import bline_runtime as bline

        own: dict[str, Path] = {"drafter": drafter.expanduser().resolve()} if drafter else {}
        folder = Path(source).expanduser()
        try:
            if folder.is_dir():
                own["model"] = folder.resolve()
                entry = bline.model_in(own["model"])
            else:
                entry = bline.bline_model(source)
            name = name or entry.id
            if any(m.name == name for m in cfg.models):
                raise bline.BLineError(f"You already have a model named {name}.")
            bline.refresh_releases(cfg)
            plan = bline.install_plan(cfg, entry, own=own, name=name, gpu=gpu)
            console.print(f"[bold]{entry.display_name}[/bold], {plan['version']}")
            console.print(f"  Made by {plan['maker']}, not by Arc Llama ({plan['license']})")
            console.print(f"  Tried by us on {plan['tried']}, but we didn't read all of its code")
            console.print(f"  From {', '.join(plan['sources'])}")
            console.print(f"  To {plan['folders']['model']}", markup=False)
            console.print(f"  Download {plan['download_bytes'] / 1e9:.1f} GB, {plan['free_bytes'] / 1e9:.0f} GB free")
            if plan["updates"]:
                console.print("  This updates B-Line for your other B-Line models too")
            if plan.get("kernel_warning"):
                console.print(f"  Warning: {plan['kernel_warning']}", style="yellow", markup=False)
            if plan["problem"]:
                raise bline.BLineError(plan["problem"])
            if dry_run:
                return
            if not yes:
                click.confirm("Download and add it?", abort=True)
            if plan.get("gpu_pci_slot"):
                _unload_gpu_on_running_server(cfg, plan["gpu_pci_slot"])
            with console.status("Starting") as status:

                def progress(step: str, done: int | None, total: int | None) -> None:
                    status.update(f"{step} {100 * (done or 0) // total}%" if total else step)

                bline.install_bline(cfg, entry, image=plan["image"], folders=own, progress=progress)
            assert gpu is not None  # the plan refuses without one
            cfg = load_config(cfg_path)  # a lot can change during a 45 GB download
            model = bline.register_bline_model(cfg, entry, name=name, folders=own, gpu=gpu, port=port)
        except bline.BLineError as exc:
            raise click.ClickException(str(exc)) from exc
        cfg.bline.image = plan["image"]
        save_or_die(cfg, cfg_path)
        tell_running_server(cfg)
        console.print(f"[green]Registered[/green] [bold]{model.name}[/bold] on port {model.port}")
        console.print(f"  [dim]{bline.BLINE_ATTRIBUTION}[/dim]")

    @cli.command("add")
    @click.argument("source")
    @click.option("--name", default=None, help="Short name (default: derived from source).")
    @click.option(
        "--gpu",
        "gpu_pci_slot",
        default=None,
        help="PCI slot of the GPU to bind to (default: first enabled GPU).",
    )
    @click.option(
        "--backend",
        "backend",
        default=None,
        type=click.Choice([Backend.SYCL.value, Backend.VULKAN.value]),
        help="Runtime backend for this model only (default: the GPU's backend).",
    )
    @click.option(
        "--port",
        type=int,
        default=None,
        help="Backend port for this model's llama-server (default: auto).",
    )
    @click.option("--ctx", "ctx_override", type=int, default=None, help="Override context length.")
    @click.option(
        "--kv",
        "kv_type",
        type=click.Choice(["f16", "q8_0", "q5_1", "q4_0"]),
        default=None,
        help="Override KV cache type (applies to both K and V).",
    )
    @click.option("--display-name", default="", help="Human-friendly name.")
    @click.option(
        "--kv-class",
        type=click.Choice(
            [
                "default",
                "moe_a3b",
                "qwen3_dense",
                "qwen3_27b_dense",
                "qwen2_5",
                "gemma_swa",
                "phi4",
                "llama3",
                "deepseek_r1_distill",
            ]
        ),
        default="default",
        help="KV-class hint, used for VRAM estimation.",
    )
    @click.option("--alias", "aliases", multiple=True, help="Extra match strings (repeatable).")
    @click.option(
        "--spec-type",
        "spec_type",
        default=None,
        help="Speculative decoding type (e.g. draft-mtp). Auto-detected for models "
        "with embedded MTP heads or a sidecar draft GGUF.",
    )
    @click.option(
        "--spec-draft-model",
        "spec_draft_model",
        default=None,
        help="Path to a sidecar speculative-draft GGUF (--spec-draft-model). "
        "Auto-detected from a sibling mtp-/draft- file when present.",
    )
    @click.option(
        "--spec-draft-ngl",
        "spec_draft_ngl",
        type=int,
        default=None,
        help="GPU layers for the draft model (--spec-draft-ngl); default 999.",
    )
    @click.option(
        "--ubatch-size",
        "ubatch_size",
        type=int,
        default=None,
        help="Ubatch size (-ub). Left unset by default; llama.cpp picks its own.",
    )
    @click.option(
        "--batch-size",
        "batch_size",
        type=int,
        default=None,
        help="Logical batch size (-b). Must be >= ubatch-size if both are set.",
    )
    @click.option(
        "--from-hf",
        is_flag=True,
        help="Treat SOURCE as a Hugging Face spec (`org/repo` or `org/repo:Q4_K_M`).",
    )
    @click.option("--hf-token", default=None, help="HF token for gated repos.")
    @click.option(
        "--engine",
        type=click.Choice(["llama_cpp", "bline"]),
        default="llama_cpp",
        show_default=True,
        help="bline: SOURCE is qwen4-35b-a3b-24gb, muse-glimmer-1.5-30b-24gb, or a folder that already holds one of them.",
    )
    @click.option(
        "--drafter", type=click.Path(path_type=Path), default=None,
        help="With --engine bline: a folder that already holds its helper model.",
    )
    @click.option("--dry-run", is_flag=True, help="With --engine bline: show what it would download, then stop.")
    @click.option("--yes", is_flag=True, help="With --engine bline: don't ask before downloading.")
    @click.pass_context
    def add(
        ctx: click.Context,
        source: str,
        name: str | None,
        gpu_pci_slot: str | None,
        backend: str | None,
        port: int | None,
        ctx_override: int | None,
        kv_type: str | None,
        display_name: str,
        kv_class: str,
        aliases: tuple[str, ...],
        spec_type: str | None,
        spec_draft_model: str | None,
        spec_draft_ngl: int | None,
        ubatch_size: int | None,
        batch_size: int | None,
        from_hf: bool,
        hf_token: str | None,
        engine: str,
        drafter: Path | None,
        dry_run: bool,
        yes: bool,
    ) -> None:
        """Register a model. SOURCE is either a local GGUF path or a HF spec."""
        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        if not cfg.gpus:
            console.print("[red]No GPUs in config — run [bold]arc-llama init[/bold] first.[/red]")
            sys.exit(1)

        # Pick GPU
        if gpu_pci_slot is None:
            enabled = [g for g in cfg.gpus if g.enabled]
            if not enabled:
                console.print("[red]No enabled GPUs in config.[/red]")
                sys.exit(1)
            gpu_pci_slot = enabled[0].pci_slot

        selected_gpu = cfg.find_gpu(gpu_pci_slot)
        if engine == "bline":
            _add_bline(cfg, cfg_path, source, name, drafter, selected_gpu, port, dry_run=dry_run, yes=yes)
            return
        runtime_override = None
        if backend is not None and selected_gpu is not None and backend != selected_gpu.backend:
            candidates = [item for item in installed_runtimes(cfg) if item[1] == backend]
            if not candidates:
                raise click.ClickException(
                    f"No {backend} runtime installed. Run: arc-llama install-runtime --backend {backend} --no-set-default"
                )
            runtime_override = max(candidates, key=lambda item: (
                item[0] == LLAMA_CPP_BUILD,
                int(item[0][1:]) if item[0].startswith("b") and item[0][1:].isdigit() else -1,
            ))[2]

        # Resolve source → file path. Local file wins if it exists; otherwise try HF.
        local_candidate = Path(source).expanduser()
        treat_as_hf = from_hf or (not local_candidate.exists() and "/" in source)
        if treat_as_hf:
            try:
                spec = parse_hf_spec(source)
            except ValueError as e:
                console.print(f"[red]{e}[/red]")
                sys.exit(1)
            target_dir = Path(cfg.paths.models_dir).expanduser() / spec.repo.split("/")[-1]
            console.print(f"[bold]Downloading[/bold] {spec.repo} → {target_dir}")
            try:
                path = download_from_hf(spec, target_dir=target_dir, token=hf_token)
            except (RuntimeError, FileNotFoundError, ValueError) as e:
                console.print(f"[red]{e}[/red]")
                sys.exit(1)
            derived_name = name or _slugify_for_name(target_dir.name, path.name)
        else:
            path = local_candidate.resolve()
            if not path.exists():
                console.print(f"[red]File not found: {path}[/red]")
                sys.exit(1)
            derived_name = name or _slugify_for_name(path.parent.name, path.name)

        # Recipe overrides
        overrides: dict = {}
        if ctx_override is not None:
            overrides["ctx"] = int(ctx_override)
        if kv_type is not None:
            overrides["cache_type_k"] = kv_type
            overrides["cache_type_v"] = kv_type
        if spec_type is not None:
            overrides["spec_type"] = spec_type
        if spec_draft_model is not None:
            overrides["spec_draft_model"] = str(Path(spec_draft_model).expanduser().resolve())
            overrides.setdefault("spec_type", "draft-mtp")
            overrides.setdefault("spec_draft_ngl", 999)
        if spec_draft_ngl is not None:
            overrides["spec_draft_ngl"] = spec_draft_ngl
        if ubatch_size is not None:
            overrides["ubatch_size"] = ubatch_size
        if batch_size is not None:
            overrides["batch_size"] = batch_size

        try:
            mc = add_local_model(
                cfg,
                name=derived_name,
                path=str(path),
                gpu_pci_slot=gpu_pci_slot,
                port=port,
                display_name=display_name,
                kv_class=kv_class,
                aliases=list(aliases) if aliases else None,
                recipe_overrides=overrides or None,
            )
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)

        if runtime_override is not None:
            from arc_llama.launcher import model_backend

            mc.llama_server = str(runtime_override)
            if selected_gpu is not None and mc.recipe.get("flash_attn") == "off" and model_backend(cfg, mc, selected_gpu) == Backend.SYCL:
                mc.recipe["flash_attn"] = "on"
                console.print("Flash attention set to on for this model's SYCL runtime.", markup=False)
        if selected_gpu is not None:
            bin_path = Path(cfg.model_llama_server(mc)).expanduser()
            if bin_path.exists():
                bin_backend = detect_llama_server_backend(bin_path)
                expected_backend = backend or selected_gpu.backend
                if bin_backend is not None and bin_backend.value != expected_backend:
                    console.print(
                        f"[yellow]Warning: model {mc.name} requests '{expected_backend}', "
                        f"but {bin_path} appears to be a '{bin_backend.value}' binary.[/yellow]"
                    )
        save_or_die(cfg, cfg_path)
        tell_running_server(cfg)
        recipe = mc.launch_recipe()
        ctx_info = f"ctx={recipe.ctx}"
        batch_info = ""
        if recipe.ubatch_size is not None:
            batch_info += f" ub={recipe.ubatch_size}"
        if recipe.batch_size is not None:
            batch_info += f" b={recipe.batch_size}"
        console.print(
            f"[green]Registered {mc.name}[/green] on {gpu_pci_slot}, port {mc.port} "
            f"({ctx_info}{batch_info})"
        )

    def _slugify_for_name(parent: str, file: str) -> str:
        import re

        base = parent.lower()
        base = re.sub(r"[^a-z0-9._-]+", "-", base).strip("-")
        if not base:
            base = "model"
        m = re.search(r"(IQ\d[A-Z0-9_]*|Q\d[A-Z0-9_]*|UD-[A-Z0-9_]+)", file, re.IGNORECASE)
        if m:
            base = f"{base}-{m.group(1).lower()}"
        return base

    @cli.command("model-runtime")
    @click.argument("name")
    @click.option("--llama-server", default=None, help="Executable for this model only; empty uses the global default.")
    @click.option("--env", "variables", multiple=True, help="Model-only KEY=value; repeat for multiple variables.")
    @click.option("--unset-env", multiple=True, help="Remove a model-only environment override.")
    @click.option("--oneapi-setvars", default=None, help="oneAPI setvars script this model's runtime was built against; empty uses the global one.")
    @click.option("--reset", is_flag=True, help="Clear this model's binary, oneAPI and environment overrides.")
    @click.pass_context
    def model_runtime(ctx, name, llama_server, variables, unset_env, oneapi_setvars, reset):
        """Show or configure one model's runtime without changing global defaults."""
        from arc_llama.config import validate_model_runtime
        from arc_llama.engines import engine_capabilities
        from arc_llama.launcher import model_backend

        cfg = load_config(ctx.obj["config_path"])
        model = cfg.find_model(name)
        if model is None:
            raise click.ClickException(unknown_model_message(cfg, name))
        engine_caps = engine_capabilities(model)
        if not engine_caps.supports_llama_settings and (
            llama_server is not None or oneapi_setvars is not None
        ):
            raise click.ClickException(engine_caps.settings_reason)
        binary = "" if reset else model.llama_server
        env = {} if reset else dict(model.env)
        setvars = "" if reset else model.oneapi_setvars
        if llama_server is not None:
            binary = llama_server
        if oneapi_setvars is not None:
            setvars = oneapi_setvars
        for key in unset_env:
            env.pop(key, None)
        for assignment in variables:
            key, separator, value = assignment.partition("=")
            if not separator:
                raise click.ClickException("--env requires KEY=value")
            env[key] = value
        try:
            validate_model_runtime(binary, env, setvars)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if reset or llama_server is not None or oneapi_setvars is not None or variables or unset_env:
            model.llama_server, model.env, model.oneapi_setvars = binary, env, setvars
            gpu = cfg.find_gpu(model.gpu_pci_slot)
            recipe = model.recipe or {}
            if (
                engine_caps.supports_llama_settings
                and gpu is not None
                and recipe.get("flash_attn") == "off"
                and model_backend(cfg, model, gpu) == Backend.SYCL
            ):
                # A recipe sized for Vulkan's scalar FA; SYCL needs FA for its compute buffer to fit.
                model.recipe = {**recipe, "flash_attn": "on"}
                console.print("Flash attention set to on for this model's SYCL runtime.", markup=False)
            save_or_die(cfg, ctx.obj["config_path"])
            console.print("[green]Saved. Reload the service config to activate; only this model's override changes.[/green]")
        if engine_caps.supports_llama_settings:
            console.print(f"Runtime: {cfg.model_llama_server(model)}", markup=False)
            console.print(f"oneAPI: {model.oneapi_setvars or 'global default'}", markup=False)
        else:
            console.print(f"Engine: {engine_caps.label}", markup=False)
        console.print("Environment overrides: " + (", ".join(sorted(env)) or "none"), markup=False)

    # ===========================================================================
    # scan
    # ===========================================================================

    def _persist_scan_roots(cfg: Config, extras: list[Path]) -> list[str]:
        """Persist explicit scan roots into paths.scan_paths (deduped).

        Returns the string forms newly added to the config. Already-listed
        roots (or roots equal to models_dir) are left alone, so a repeated
        `scan /srv/models` is a no-op rather than a growing list.
        """
        added: list[str] = []
        known: set[str] = set()
        for s in cfg.paths.scan_paths:
            try:
                known.add(str(Path(s).expanduser().resolve()))
            except OSError:
                known.add(s)
        try:
            models_dir_r = str(Path(cfg.paths.models_dir).expanduser().resolve())
        except OSError:
            models_dir_r = cfg.paths.models_dir
        for p in extras:
            try:
                r = p.expanduser().resolve()
                key = str(r)
                display = str(r)
            except OSError:
                key = display = str(p)
            if key in known or key == models_dir_r:
                continue
            known.add(key)
            cfg.paths.scan_paths.append(display)
            added.append(display)
        return added

    def _do_scan(cfg: Config, extra_paths: list[Path]) -> list:
        result = scan_models(cfg, extra_paths)
        return result.new

    @cli.command("scan")
    @click.argument("paths", nargs=-1, type=click.Path(exists=True, file_okay=False))
    @click.option(
        "--gpu",
        "gpu_pci_slot",
        default=None,
        help="Bind newly discovered models to this PCI slot (default: first enabled GPU).",
    )
    @click.option(
        "--prune/--no-prune",
        default=False,
        help="Also remove registered models whose GGUF no longer exists (default: off).",
    )
    @click.option(
        "--persist/--no-persist",
        default=True,
        help="Save the resulting config to disk (default: on). Disable for a dry-run.",
    )
    @click.pass_context
    def scan_cmd(
        ctx: click.Context,
        paths: tuple[str, ...],
        gpu_pci_slot: str | None,
        prune: bool,
        persist: bool,
    ) -> None:
        """Walk scan paths for GGUFs and auto-register anything new.

        Prints counts for new, unchanged, skipped (auxiliary) and stale
        (missing-file) entries. Default is non-destructive: stale entries are
        only reported. Pass --prune to remove them from the config. Explicit
        directory arguments are persisted to paths.scan_paths so future scans
        (including zero-config scan at startup) cover them too.
        """
        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        if not cfg.gpus:
            console.print("[red]No GPUs in config — run [bold]arc-llama init[/bold] first.[/red]")
            sys.exit(1)
        extras = [Path(p) for p in paths]
        new_roots = _persist_scan_roots(cfg, extras)
        try:
            result = scan_models(cfg, extras, gpu_pci_slot=gpu_pci_slot, prune=prune)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)

        # Counts: always print, so a no-op scan still tells the user what happened.
        color = "green" if result.new or result.pruned else "dim"
        console.print(f"[{color}]Scan: {result.counts_line()}.[/{color}]")

        if result.new:
            console.print(
                f"[green]Registered {len(result.new)} new model(s):[/green] "
                + ", ".join(m.name for m in result.new)
            )
        if result.skipped_aux:
            console.print(
                "[dim]Skipped auxiliary GGUFs (mmproj/MTP sidecars): "
                + ", ".join(p.name for p in result.skipped_aux)
                + "[/dim]"
            )
        if result.skipped_dirs:
            console.print(
                "[dim]Skipped directories (cache/aux): "
                + ", ".join(p.name for p in result.skipped_dirs)
                + "[/dim]"
            )
        if result.pruned:
            console.print(
                f"[green]Pruned {len(result.pruned)} stale model(s):[/green] "
                + ", ".join(m.name for m in result.pruned)
            )
        elif result.stale:
            names = ", ".join(m.name for m in result.stale)
            console.print(
                f"[yellow]{len(result.stale)} registered model(s) point at missing files: "
                f"{names}. Re-run with --prune to remove them.[/yellow]"
            )
        if new_roots:
            console.print(
                "[dim]Added to paths.scan_paths"
                + (" (NOT saved — --no-persist)" if not persist else "")
                + ": "
                + ", ".join(str(Path(r).expanduser()) for r in new_roots)
                + "[/dim]"
            )
        if not result.new and not result.pruned and not result.stale and not result.skipped_aux:
            scanned = [cfg.paths.models_dir, *cfg.paths.scan_paths]
            console.print("[dim]Scanned: " + ", ".join(scanned) + "[/dim]")

        if persist:
            save_or_die(cfg, cfg_path)
        else:
            console.print("[dim]--no-persist: config NOT saved.[/dim]")

    # ===========================================================================
    # remove
    # ===========================================================================

    @cli.command("remove")
    @click.argument("name")
    @click.pass_context
    def remove(ctx: click.Context, name: str) -> None:
        """Remove a model from the config (does NOT delete the GGUF)."""
        cfg_path: Path = ctx.obj["config_path"]
        cfg = load_config(cfg_path)
        before = len(cfg.models)
        cfg.models = [m for m in cfg.models if m.name != name]
        if len(cfg.models) == before:
            console.print(f"[yellow]No model named {name!r}.[/yellow]")
            sys.exit(1)
        save_or_die(cfg, cfg_path)
        console.print(f"[green]Removed {name}.[/green]")

    return {
        "gpus_cmd": gpus_cmd,
        "_print_gpu_table": _print_gpu_table,
        "list_models": list_models,
        "add": add,
        "_slugify_for_name": _slugify_for_name,
        "_persist_scan_roots": _persist_scan_roots,
        "_do_scan": _do_scan,
        "scan_cmd": scan_cmd,
        "remove": remove,
    }
