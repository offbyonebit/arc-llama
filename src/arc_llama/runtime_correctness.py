"""Small, once-per-change inference checks; failures warn and never stop a model."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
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
    try:
        path = _path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"schema": 1, "models": records}, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    except OSError:
        log.warning("Could not save runtime correctness checks", exc_info=True)


def _checkable_model(model: ModelConfig) -> bool:
    recipe = model.recipe or {}
    return model.engine == "llama_cpp" and not recipe.get("embedding") and not recipe.get("reranking")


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


def mark_runtime_changed(cfg: Config) -> None:
    records = read_checks(cfg)
    for model in cfg.models:
        if _checkable_model(model):
            records[model.name] = {**records.get(model.name, {}), "pending": True, "status": "pending"}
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


def _build(cfg: Config, model: ModelConfig) -> str:
    from arc_llama.benchmark import llama_cpp_build

    binary = _binary(cfg, model)
    try:
        marker = json.loads((Path(binary).expanduser().resolve().parent / ".arc-llama-runtime.json").read_text(encoding="utf-8"))
        if isinstance(marker, dict) and isinstance(marker.get("tag"), str):
            return str(marker["tag"])
    except (OSError, ValueError):
        pass
    return llama_cpp_build(binary) or "build not reported"


class RuntimeCorrectness:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.records = read_checks(cfg)
        self.active: set[str] = set()
        # Existing installations get an observed baseline, not an invented passing result.
        self.initial = {m.name: fingerprint(cfg, m) for m in cfg.models} if cfg.server.runtime_self_check else {}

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
        previous = disk_records.get(model.name) or self.records.get(model.name, {})
        old = previous.get("fingerprint") or self.initial.get(model.name)
        if old is None:
            return False
        current = fingerprint(self.cfg, model)
        return current is not None and current != old

    def warning(self, name: str) -> dict[str, Any] | None:
        record = self.records.get(name, {})
        return record if record.get("status") == "warning" else None

    async def after_load(self, model: ModelConfig, backend_url: str) -> None:
        recipe = model.recipe or {}
        if model.engine != "llama_cpp":
            return
        if not self.cfg.server.runtime_self_check or recipe.get("embedding") or recipe.get("reranking"):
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
                    found_garbage = await asyncio.wait_for(self._check_first_load(model, backend_url), CHECK_TIMEOUT)
                except Exception:
                    self.records[model.name] = {
                        "fingerprint": current,
                        "pending": False,
                        "status": "baseline",
                        "build": build,
                        "checked_at": time.time(),
                    }
                    _save(self.cfg, self.records)
                    return
                if not found_garbage:
                    self.records[model.name] = {
                        "fingerprint": current,
                        "pending": False,
                        "status": "passed",
                        "build": build,
                        "checked_at": time.time(),
                    }
                    _save(self.cfg, self.records)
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
                self.records[model.name] = {
                    "fingerprint": current,
                    "pending": False,
                    "kind": "new_model",
                    "status": "warning",
                    "build": build,
                    "driver": driver,
                    "detail": msg,
                    "checked_at": time.time(),
                }
                _save(self.cfg, self.records)
                log.warning("First-load check for %s on %s: %s Model remains running.", model.name, build, msg)
                return
            try:
                failures = await asyncio.wait_for(self._check(model, backend_url), CHECK_TIMEOUT)
                detail = "; ".join(failures)
            except Exception as exc:
                failures = ["check could not complete"]
                detail = f"Check could not complete ({type(exc).__name__})."
            self.records[model.name] = {"fingerprint": current, "pending": False,
                                        "kind": "runtime_change",
                                        "status": "warning" if failures else "passed", "build": build,
                                        "detail": detail, "checked_at": time.time()}
            _save(self.cfg, self.records)
            if failures:
                log.warning("Correctness check for %s on %s: %s. Model remains running; consider arc-llama runtime rollback.", model.name, build, detail)
        finally:
            self.active.discard(model.name)

    async def _check_first_load(self, model: ModelConfig, backend_url: str) -> bool:
        from arc_llama.http_client import async_http_client

        async with async_http_client(
            timeout=REQUEST_TIMEOUT, follow_redirects=False, httpx_module=httpx
        ) as client:
            for prompt, _expected in PROMPTS:
                response = await client.post(backend_url + "/v1/chat/completions", json={
                    "model": model.name, "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": 32, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                response.raise_for_status()
                message = response.json()["choices"][0]["message"]
                if isinstance(message, dict) and _is_garbage_answer(message):
                    return True
        return False

    async def _check(self, model: ModelConfig, backend_url: str) -> list[str]:
        from arc_llama.http_client import async_http_client

        failures = []
        async with async_http_client(
            timeout=REQUEST_TIMEOUT, follow_redirects=False, httpx_module=httpx
        ) as client:
            for prompt, expected in PROMPTS:
                response = await client.post(backend_url + "/v1/chat/completions", json={
                    "model": model.name, "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": 32, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                response.raise_for_status()
                content = response.json()["choices"][0]["message"].get("content") or ""
                text = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I)
                if not re.search(r"\b" + re.escape(expected) + r"\b", text, flags=re.I):
                    failures.append(f"Expected {expected!r} in a short answer")
        return failures
