"""Small, once-per-change inference checks; failures warn and never stop a model."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from arc_llama.config import Config, ModelConfig
from arc_llama.model_compatibility import runtime_identity

log = logging.getLogger(__name__)
PROMPTS = (("What is 2 + 2? Reply with only the digit.", "4"),
           ("Repeat only this word: lantern", "lantern"))
# A first SYCL launch, or one where the kernels aren't cached, can take about
# 20 s longer for kernel compile (docs/gpu-setup.md), so a good runtime needs
# room for it before a timeout warns.
REQUEST_TIMEOUT = 60
CHECK_TIMEOUT = 90


def _path(cfg: Config) -> Path:
    return Path(cfg.paths.state_dir).expanduser() / "runtime" / "correctness.json"


def read_checks(cfg: Config) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_path(cfg).read_text(encoding="utf-8"))
        models = data.get("models", {}) if isinstance(data, dict) else {}
        return {name: value for name, value in models.items() if isinstance(value, dict)} if isinstance(models, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(cfg: Config, records: dict[str, dict[str, Any]]) -> None:
    temp_path: Path | None = None
    try:
        path = _path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"schema": 1, "models": records}, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.stem + ".",
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(payload)
        temp_path.replace(path)
        temp_path = None
    except OSError:
        log.warning("Could not save runtime correctness checks", exc_info=True)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _checkable_model(model: ModelConfig, *, engine: str | None = None) -> bool:
    recipe = model.recipe or {}
    if recipe.get("embedding") or recipe.get("reranking"):
        return False
    if model.engine not in {"llama_cpp", "bline"}:
        return False
    return engine is None or model.engine == engine


def _is_garbage_answer(message: dict[str, Any]) -> bool:
    """Return True only for empty (no thinking) or strongly repetitive garbage output."""
    raw_content = message.get("content")
    content = raw_content if isinstance(raw_content, str) else ""
    raw_reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
    think_blocks = re.findall(r"<think>(.*?)(?:</think>|$)", content, flags=re.S | re.I)
    has_thinking = bool(reasoning.strip() or any(block.strip() for block in think_blocks))
    text = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I).strip()
    if not text:
        return not has_thinking

    compact = re.sub(r"\s+", "", text).lower()
    if len(compact) >= 4 and len(set(compact)) == 1:
        return True
    if len(compact) >= 8:
        counts = Counter(compact)
        if len(counts) <= 2 or max(counts.values()) / len(compact) >= 0.8:
            return True
    if len(compact) >= 12:
        for period in range(1, 7):
            best = max(
                (m.end() - m.start() for m in re.finditer(rf"(.{{{period}}})\1{{3,}}", compact)),
                default=0,
            )
            if best / len(compact) >= 0.8:
                return True

    words = text.lower().split()
    return len(words) >= 6 and max(Counter(words).values()) / len(words) >= 0.75


def _driver_version_for_model(cfg: Config, model: ModelConfig) -> str:
    try:
        from arc_llama.detect import detect_gpus

        _ = cfg
        gpus = detect_gpus(enrich=False)
        slot = (model.gpu_pci_slot or "").lower()
        matched = next((g for g in gpus if g.pci_slot.lower() == slot), None)
        if matched is None and len(gpus) == 1:
            matched = gpus[0]
        driver = (matched.driver or "").strip() if matched is not None else ""
        return driver
    except Exception:  # noqa: BLE001 - warning must still be recorded without driver text
        return ""


def mark_runtime_changed(cfg: Config, *, engine: str = "llama_cpp") -> None:
    records = read_checks(cfg)
    for model in cfg.models:
        if _checkable_model(model, engine=engine):
            updated = {**records.get(model.name, {}), "pending": True, "status": "pending"}
            updated.pop("outcome", None)
            records[model.name] = updated
    _save(cfg, records)


def _binary(cfg: Config, model: ModelConfig) -> str:
    command = str(Path(cfg.model_llama_server(model)).expanduser())
    return shutil.which(command, path=model.env.get("PATH")) or command


def fingerprint(cfg: Config, model: ModelConfig) -> str | None:
    identity = runtime_identity(_binary(cfg, model), env=model.env or None)
    if identity is None:
        return None
    gpu = cfg.find_gpu(model.gpu_pci_slot)
    values = (identity, model.gpu_pci_slot, gpu.backend if gpu else None)
    return hashlib.sha256(repr(values).encode()).hexdigest()


def bline_fingerprint(cfg: Config, model: ModelConfig, build: str) -> str:
    _ = cfg
    # B-Line runs in Docker via ZE_AFFINITY_MASK and never depends on gpu.backend,
    # so llama.cpp SYCL<->Vulkan switches must not trigger B-Line checks.
    values = ("bline", build, model.gpu_pci_slot)
    return hashlib.sha256(repr(values).encode()).hexdigest()


def _normalize_input_modalities(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    cleaned = [item.strip().lower() for item in raw if isinstance(item, str) and item.strip()]
    return list(dict.fromkeys(cleaned)) if cleaned else None


def parse_bline_model_info(
    payload: dict[str, Any], *, model_name: str | None = None
) -> dict[str, Any]:
    """Extract ``build`` and ``input_modalities`` from a B-Line ``/v1/models`` JSON object."""
    build: str | None = None
    modalities: list[str] | None = None
    items = payload.get("data")
    if isinstance(items, list):
        candidates = [item for item in items if isinstance(item, dict)]
        build_candidates = (
            sorted(candidates, key=lambda item: item.get("id") != model_name)
            if model_name
            else candidates
        )
        for item in build_candidates:
            raw_build = item.get("build")
            if isinstance(raw_build, str) and raw_build.strip():
                build = raw_build.strip()
                break
            meta = item.get("meta")
            if isinstance(meta, dict):
                meta_build = meta.get("build")
                if isinstance(meta_build, str) and meta_build.strip():
                    build = meta_build.strip()
                    break

        mod_candidates: list[dict[str, Any]]
        if model_name:
            exact = [item for item in candidates if item.get("id") == model_name]
            if exact:
                mod_candidates = exact
            elif len(candidates) == 1:
                mod_candidates = candidates
            else:
                mod_candidates = []
        else:
            mod_candidates = candidates
        for item in mod_candidates:
            mods = _normalize_input_modalities(item.get("input_modalities"))
            if mods is None:
                meta = item.get("meta")
                if isinstance(meta, dict):
                    mods = _normalize_input_modalities(meta.get("input_modalities"))
            if mods is not None:
                modalities = mods
                break
    else:
        modalities = _normalize_input_modalities(payload.get("input_modalities"))

    if build is None:
        top_build = payload.get("build")
        if isinstance(top_build, str) and top_build.strip():
            build = top_build.strip()
    return {"build": build, "input_modalities": modalities}


async def fetch_bline_model_info(
    backend_url: str,
    auth_token: str | None = None,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Read B-Line's reported ``build`` and ``input_modalities`` from ``GET /v1/models``."""
    from arc_llama.http_client import async_http_client

    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
    async with async_http_client(
        timeout=10.0, follow_redirects=False, httpx_module=httpx
    ) as client:
        response = await client.get(f"{backend_url.rstrip('/')}/v1/models", headers=headers)
    if response.status_code != 200 or not response.content.strip():
        return {"build": None, "input_modalities": None}
    try:
        payload = response.json()
    except ValueError:
        return {"build": None, "input_modalities": None}
    if not isinstance(payload, dict):
        return {"build": None, "input_modalities": None}
    return parse_bline_model_info(payload, model_name=model_name)


async def fetch_bline_build(
    backend_url: str,
    auth_token: str | None = None,
    *,
    model_name: str | None = None,
) -> str | None:
    """Read B-Line's reported ``build`` string from ``GET /v1/models``."""
    info = await fetch_bline_model_info(backend_url, auth_token, model_name=model_name)
    build = info.get("build")
    return build if isinstance(build, str) else None


def _build(cfg: Config, model: ModelConfig) -> str:
    from arc_llama.benchmark import llama_cpp_build

    binary = _binary(cfg, model)
    for folder in list(Path(binary).expanduser().resolve().parents)[:3]:
        try:
            marker = json.loads((folder / ".arc-llama-runtime.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(marker, dict) and isinstance(marker.get("tag"), str):
            return str(marker["tag"])
    return llama_cpp_build(binary) or "build not reported"


class RuntimeCorrectness:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.records = read_checks(cfg)
        self.active: set[str] = set()
        # Existing installations get an observed baseline, not an invented passing result.
        # B-Line's build is only known once B-Line runs, so skip it here.
        self.initial = (
            {m.name: fingerprint(cfg, m) for m in cfg.models if m.engine == "llama_cpp"}
            if cfg.server.runtime_self_check
            else {}
        )

    def is_pending(self, name: str) -> bool:
        if not self.cfg.server.runtime_self_check:
            return False
        model = next((m for m in self.cfg.models if m.name == name), None)
        if model is None or not _checkable_model(model):
            return False
        return name in self.active or bool(self.records.get(name, {}).get("pending"))

    def is_runtime_changed(self, model: ModelConfig) -> bool:
        if not self.cfg.server.runtime_self_check or not _checkable_model(model):
            return False
        # Keep disk reads local: router calls this in a worker thread, so never mutate self.records here.
        disk_records = read_checks(self.cfg)
        if model.name in self.active or bool(disk_records.get(model.name, {}).get("pending")):
            return True
        if model.engine == "bline":
            return False
        previous = disk_records.get(model.name) or self.records.get(model.name, {})
        old = previous.get("fingerprint") or self.initial.get(model.name)
        if old is None:
            return False
        current = fingerprint(self.cfg, model)
        return current is not None and current != old

    def warning(self, name: str) -> dict[str, Any] | None:
        record = self.records.get(name, {})
        return record if record.get("status") == "warning" else None

    def _save_record(self, model_name: str, record: dict[str, Any]) -> None:
        disk = read_checks(self.cfg)
        self.records = {**disk, model_name: record}
        _save(self.cfg, self.records)

    def _save_bline_unavailable(
        self,
        model_name: str,
        current: str,
        build: str,
        detail: str,
    ) -> None:
        self._save_record(
            model_name,
            {
                "fingerprint": current,
                "pending": False,
                "engine": "bline",
                "kind": "runtime_change",
                "status": "unavailable",
                "outcome": "unavailable",
                "build": build,
                "detail": detail,
                "checked_at": time.time(),
            },
        )
        log.warning(
            "Correctness check for %s on B-Line %s could not run: %s",
            model_name,
            build,
            detail,
        )

    async def after_load(
        self,
        model: ModelConfig,
        backend_url: str,
        auth_token: str | None = None,
    ) -> None:
        if not self.cfg.server.runtime_self_check or not _checkable_model(model):
            return
        if model.engine == "bline":
            await self._after_load_bline(model, backend_url, auth_token)
            return
        self.active.add(model.name)
        try:
            current = await asyncio.to_thread(fingerprint, self.cfg, model)
            if current is None:
                return
            self.records.update(read_checks(self.cfg))
            previous = self.records.get(model.name, {})
            old = previous.get("fingerprint") or self.initial.get(model.name)
            is_runtime_change = bool(previous.get("pending")) or (old is not None and old != current)
            is_first_load = not previous and not is_runtime_change
            if not is_runtime_change and not is_first_load:
                return
            build = "build not reported"
            try:
                build = await asyncio.wait_for(asyncio.to_thread(_build, self.cfg, model), 5)
            except Exception:
                pass
            if is_first_load:
                try:
                    found_garbage = await asyncio.wait_for(
                        self._check_first_load(model, backend_url, auth_token=auth_token),
                        CHECK_TIMEOUT,
                    )
                except Exception:
                    self._save_record(
                        model.name,
                        {
                            "fingerprint": current,
                            "pending": False,
                            "engine": "llama_cpp",
                            "status": "baseline",
                            "build": build,
                            "checked_at": time.time(),
                        },
                    )
                    return
                if not found_garbage:
                    self._save_record(
                        model.name,
                        {
                            "fingerprint": current,
                            "pending": False,
                            "engine": "llama_cpp",
                            "status": "passed",
                            "outcome": "passed",
                            "build": build,
                            "checked_at": time.time(),
                        },
                    )
                    return
                driver = await asyncio.to_thread(_driver_version_for_model, self.cfg, model)
                msg = "This model answers nonsense on your card"
                if driver:
                    msg += f" (driver: {driver})"
                gpu = self.cfg.find_gpu(model.gpu_pci_slot)
                if gpu is not None and gpu.arch == "battlemage" and gpu.backend == "vulkan":
                    msg += ". Try setting GGML_VK_DISABLE_COOPMAT=1 in this model's settings."
                else:
                    msg += "."
                self._save_record(
                    model.name,
                    {
                        "fingerprint": current,
                        "pending": False,
                        "engine": "llama_cpp",
                        "kind": "new_model",
                        "status": "warning",
                        "outcome": "wrong_answer",
                        "build": build,
                        "driver": driver,
                        "detail": msg,
                        "checked_at": time.time(),
                    },
                )
                log.warning("First-load check for %s on %s: %s Model remains running.", model.name, build, msg)
                return
            outcome = "passed"
            try:
                failures = await asyncio.wait_for(
                    self._check(model, backend_url, auth_token=auth_token), CHECK_TIMEOUT
                )
                detail = "; ".join(failures)
                if failures:
                    outcome = "wrong_answer"
            except httpx.HTTPStatusError as exc:
                failures = ["check could not complete"]
                outcome = "unavailable"
                detail = f"Check could not ask the model (HTTP {exc.response.status_code})."
            except Exception as exc:
                failures = ["check could not complete"]
                outcome = "unavailable"
                detail = f"Check could not complete ({type(exc).__name__})."
            self._save_record(
                model.name,
                {
                    "fingerprint": current,
                    "pending": False,
                    "engine": "llama_cpp",
                    "kind": "runtime_change",
                    "status": "warning" if failures else "passed",
                    "outcome": outcome,
                    "build": build,
                    "detail": detail,
                    "checked_at": time.time(),
                },
            )
            if failures:
                log.warning(
                    "Correctness check for %s on %s: %s. Model remains running; consider arc-llama runtime rollback.",
                    model.name,
                    build,
                    detail,
                )
        finally:
            self.active.discard(model.name)

    async def _after_load_bline(
        self,
        model: ModelConfig,
        backend_url: str,
        auth_token: str | None = None,
    ) -> None:
        self.active.add(model.name)
        try:
            try:
                build = await asyncio.wait_for(
                    fetch_bline_build(backend_url, auth_token, model_name=model.name), 10
                )
            except Exception:
                build = None
            if not build:
                return
            current = bline_fingerprint(self.cfg, model, build)
            self.records.update(read_checks(self.cfg))
            previous = self.records.get(model.name, {})
            if not previous or (not previous.get("fingerprint") and not previous.get("pending")):
                self._save_record(
                    model.name,
                    {
                        "fingerprint": current,
                        "pending": False,
                        "engine": "bline",
                        "status": "baseline",
                        "build": build,
                        "checked_at": time.time(),
                    },
                )
                return
            if (
                not previous.get("pending")
                and previous.get("fingerprint") == current
                and previous.get("build") == build
            ):
                return
            try:
                failures = await asyncio.wait_for(
                    self._check(model, backend_url, auth_token=auth_token), CHECK_TIMEOUT
                )
            except httpx.HTTPStatusError as exc:
                self._save_bline_unavailable(
                    model.name,
                    current,
                    build,
                    f"Check could not ask B-Line (HTTP {exc.response.status_code}).",
                )
                return
            except Exception as exc:
                self._save_bline_unavailable(
                    model.name,
                    current,
                    build,
                    f"Check could not ask B-Line ({type(exc).__name__}).",
                )
                return
            detail = "; ".join(failures)
            self._save_record(
                model.name,
                {
                    "fingerprint": current,
                    "pending": False,
                    "engine": "bline",
                    "kind": "runtime_change",
                    "status": "warning" if failures else "passed",
                    "outcome": "wrong_answer" if failures else "passed",
                    "build": build,
                    "detail": detail,
                    "checked_at": time.time(),
                },
            )
            if failures:
                log.warning(
                    "Correctness check for %s on B-Line %s: %s. Model remains running; consider updating or reinstalling B-Line.",
                    model.name,
                    build,
                    detail,
                )
        finally:
            self.active.discard(model.name)

    async def _check_first_load(
        self,
        model: ModelConfig,
        backend_url: str,
        *,
        auth_token: str | None = None,
    ) -> bool:
        from arc_llama.http_client import async_http_client

        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
        async with async_http_client(
            timeout=REQUEST_TIMEOUT, follow_redirects=False, httpx_module=httpx
        ) as client:
            for prompt, _expected in PROMPTS:
                payload: dict[str, Any] = {
                    "model": model.name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 32,
                    "stream": False,
                }
                if model.engine != "bline":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                response = await client.post(
                    backend_url + "/v1/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                message = response.json()["choices"][0]["message"]
                if isinstance(message, dict) and _is_garbage_answer(message):
                    return True
        return False

    async def _check(
        self,
        model: ModelConfig,
        backend_url: str,
        *,
        auth_token: str | None = None,
    ) -> list[str]:
        from arc_llama.http_client import async_http_client

        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
        failures = []
        async with async_http_client(
            timeout=REQUEST_TIMEOUT, follow_redirects=False, httpx_module=httpx
        ) as client:
            for prompt, expected in PROMPTS:
                payload: dict[str, Any] = {
                    "model": model.name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 32,
                    "stream": False,
                }
                if model.engine != "bline":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                response = await client.post(
                    backend_url + "/v1/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"].get("content") or ""
                text = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I)
                if not re.search(r"\b" + re.escape(expected) + r"\b", text, flags=re.I):
                    failures.append(f"Expected {expected!r} in a short answer")
        return failures
