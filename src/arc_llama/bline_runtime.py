"""B-Line as an engine beside llama.cpp, in its own Docker container. Linux only.

B-Line is made by nxtlvltech, not by Arc Llama. Only the image named here runs,
and only model files on the lists in ``data/`` are accepted: both were picked by
hand, and a moved tag or a changed upload can't slip in.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, fields
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from arc_llama.arch import Arch
from arc_llama.config import Config, GPUConfig, ModelConfig, default_state_dir
from arc_llama.engines import BLINE_NO_TUNING
from arc_llama.failures import StartupFailureError
from arc_llama.gpu_ownership import container_engine_pids, host_memory_mb
from arc_llama.harness_install import HarnessInstallError, InstallCancelledError, _Context, _run
from arc_llama.models import _next_free_port
from arc_llama.runtime import RuntimeAsset, RuntimeInstallError, download_asset

if TYPE_CHECKING:
    from arc_llama.launcher import LaunchPlan

log = logging.getLogger(__name__)

BLINE_AUTHOR = "nxtlvltech"
BLINE_UPSTREAM_REPO = "https://github.com/nxtlvlyt/b-line"
BLINE_LICENSE = "Apache-2.0"
BLINE_ATTRIBUTION = (
    f"B-Line by {BLINE_AUTHOR} ({BLINE_UPSTREAM_REPO}, {BLINE_LICENSE}), built on Niluthon's Xenithium."
)
NO_TUNING = BLINE_NO_TUNING

_LOW_RAM_BELOW_GIB = 56.0  # B-Line says 40; launcher.py also wants 12 GiB kept free while a model loads
BLINE_LOW_RAM_SETTINGS: dict[str, str] = {"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "3"}
BLINE_EMERGENCY_RAM_RESERVE_MB = 4 * 1024  # 4 GiB emergency floor while B-Line loads
CHECKED_FILES = "bline-checked.json"
BLINE_CAPABILITIES_FILE = "bline-capabilities.json"
_SPARE_DISK_BYTES = 5 * 1024**3
_SCHEMA_STEPS = 100_000  # a hundred large tools need about a third of this

BLINE_MAX_IMAGES_PER_REQUEST = 16
BLINE_MAX_IMAGE_BYTES = 20 * 1024 * 1024
BLINE_MAX_TOTAL_IMAGE_BYTES = 40 * 1024 * 1024
BLINE_MAX_IMAGE_PIXELS = 25_000_000
BLINE_MAX_IMAGE_SIDE = 16_384
BLINE_MAX_OUTPUT_SIDE = 4096
_BLINE_ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"})
_BLINE_IMAGE_PART_TYPES = frozenset({"image_url", "input_image", "image"})
_BLINE_UNSUPPORTED_MEDIA_TYPES = frozenset(
    {"video_url", "video", "input_video", "audio_url", "input_audio", "audio"}
)
_BLINE_UNSUPPORTED_MEDIA_KEYS = frozenset(
    {"video_url", "video", "input_video", "audio_url", "input_audio"}
)
_BLINE_IMAGE_DATA_URI_RE = re.compile(r"^data:image/[a-z0-9.+-]+;base64,", re.IGNORECASE)
_BLINE_MEDIA_LINK_PREFIXES = ("http://", "https://", "ftp://", "file://", "//")
_BLINE_SAFE_IMAGE_DETAILS = frozenset({"low", "high", "auto"})


class BLineError(RuntimeError):
    """B-Line can't be installed or started; the message says why."""


@dataclass(frozen=True)
class BLineRelease:
    """A B-Line version that was installed and chatted with before it got on the list. Nobody read all of its code."""

    version: str
    image: str
    """Names the exact contents. A digest can't be moved to others, a tag can."""
    size: int
    tried: str
    withdrawn: bool = False
    """Turned out bad: never offered or started again."""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"v\d+(\.\d+)+", self.version):
            raise ValueError(f"not a B-Line version: {self.version}")
        if not re.fullmatch(r"ghcr\.io/nxtlvlyt/b-line@sha256:[0-9a-f]{64}", self.image):
            raise ValueError(f"not an exact B-Line image: {self.image}")
        if type(self.size) is not int or self.size <= 0 or type(self.withdrawn) is not bool or not isinstance(self.tried, str):
            raise ValueError(f"the entry for {self.version} is wrong")


def _parse_releases(text: str) -> tuple[BLineRelease, ...]:
    # What a later Arc Llama adds is skipped, or this one would miss that a version was withdrawn.
    known = {item.name for item in fields(BLineRelease)}
    return tuple(
        BLineRelease(**{key: value for key, value in item.items() if key in known}) for item in json.loads(text)["releases"]
    )


def _serial(path: Path) -> int:
    """Goes up with every list we sign, so an old one can't bring back what a later one withdrew."""
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["serial"])
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return 0


RELEASE_LIST = "bline-releases.json"
RELEASE_LIST_URL = f"https://raw.githubusercontent.com/offbyonebit/arc-llama/main/src/arc_llama/data/{RELEASE_LIST}"
RELEASE_LIST_NAMESPACE = "arc-llama-bline"
BLINE_RELEASES = _parse_releases((Path(__file__).parent / "data" / RELEASE_LIST).read_text(encoding="utf-8"))
"""The list this Arc Llama came with. Older versions stay on it while people may still run them."""


def refresh_releases(cfg: Config, *, max_age: float = 0) -> None:
    """Fetch the signed list, so a version we tried doesn't wait for a new Arc Llama. Any trouble keeps the old one."""
    from arc_llama.optimized_runtime import OptimizedRuntimeError, verify_signature

    target = _state_dir(cfg) / RELEASE_LIST
    try:
        if max_age and target.exists() and time.time() - target.stat().st_mtime < max_age:
            return
        with tempfile.TemporaryDirectory() as folder, httpx.Client(timeout=5.0) as http:
            fetched = Path(folder) / RELEASE_LIST
            for suffix in ("", ".sig"):
                reply = http.get(RELEASE_LIST_URL + suffix)
                reply.raise_for_status()
                fetched.with_name(fetched.name + suffix).write_bytes(reply.content)
            verify_signature(fetched, fetched.with_name(f"{fetched.name}.sig"), namespace=RELEASE_LIST_NAMESPACE)
            text = fetched.read_text(encoding="utf-8")
            if _serial(fetched) < _serial(target):
                raise ValueError("it is older than the one we have")
        _parse_releases(text)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.part")
        part.write_text(text, encoding="utf-8")
        os.replace(part, target)
    except (
        OptimizedRuntimeError, httpx.HTTPError, OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError,
        subprocess.TimeoutExpired,
    ) as exc:
        log.info("Kept the list of tried B-Line versions we have: %s", exc)
        with suppress(OSError):  # so max_age counts from this try
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()


def _all_releases(cfg: Config) -> list[BLineRelease]:
    """The list we came with, and what the last fetched one added or withdrew."""
    known = {release.image: release for release in BLINE_RELEASES}
    try:
        fetched = _parse_releases((_state_dir(cfg) / RELEASE_LIST).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        fetched = ()
    for release in fetched:
        if release.image not in known or release.withdrawn:
            known[release.image] = release
    return list(known.values())


def tried_releases(cfg: Config) -> tuple[BLineRelease, ...]:
    """The versions that may run, newest first."""
    return tuple(sorted(
        (release for release in _all_releases(cfg) if not release.withdrawn),
        key=lambda release: [int(part) for part in release.version[1:].split(".")], reverse=True,
    ))


def newest_release(cfg: Config) -> BLineRelease:
    releases = tried_releases(cfg)
    if not releases:
        raise BLineError("B-Line can't be installed right now: a problem was found in every version we tried.")
    return releases[0]


@dataclass(frozen=True)
class BLineFiles:
    repo: str
    revision: str
    files: tuple[RuntimeAsset, ...]

    @property
    def size(self) -> int:
        return sum(item.size for item in self.files)


@dataclass(frozen=True)
class BLineModel:
    """A model whose every file we can check, with B-Line's own drafter for it."""

    id: str
    display_name: str
    needs: str
    min_vram_mb: int
    preset: str
    """B-Line's own preset. With ``settings`` it has none for this model, and this is only our name for them."""
    folder: str
    """The folder name B-Line's preset expects under ~/models."""
    notes: str
    file_list: str
    ram_gb: int = 32
    default_ram_gib: float = 29.0
    low_ram_gib: float = 8.0
    settings: Mapping[str, str] = field(default_factory=dict)
    settings_32gb: Mapping[str, str] = field(default_factory=dict)
    """What a card with 32 GB does differently."""
    vision_preset: str = ""
    """Optional B-Line preset that enables image inputs for this model."""
    vision_note: str = ""
    """Short memory/speed tradeoff note for ``vision_preset``."""

    @property
    def parts(self) -> dict[str, BLineFiles]:
        return _load_file_list(self.file_list)


BLINE_MODELS: tuple[BLineModel, ...] = (
    BLineModel(
        id="qwen4-35b-a3b-24gb",
        display_name="Qwen4 35B A3B (B-Line)",
        needs="A Battlemage card with 24 GB, like the Arc Pro B60",
        min_vram_mb=22528,
        preset="qwen4-35b-a3b-24gb",
        folder="qwen4-35b-a3b-w4",
        notes="128K context, text only.",
        file_list="bline-qwen4-35b-a3b.json",
        vision_preset="qwen4-35b-a3b-24gb-vision",
        vision_note="Uses about 0.9 GB more GPU memory (about 550 fewer experts on the card).",
    ),
    BLineModel(
        id="muse-glimmer-1.5-30b-24gb",
        display_name="Muse Glimmer 1.5 30B (B-Line)",
        needs="A Battlemage card with 24 GB, like the Arc Pro B60",
        min_vram_mb=22528,
        preset="muse-glimmer-1.5-30b-24gb",
        folder="muse-glimmer-1.5-30b-w4",
        notes="128K context, text only. It always thinks before it answers.",
        file_list="bline-muse-glimmer-1.5-30b.json",
        ram_gb=16,
        default_ram_gib=10.0,
        low_ram_gib=8.0,
        settings={
            "XEN_Q38_TP": "1",  # one card; named after another model, but B-Line reads it here too
            "XEN_SLOTS": "1",
            "XEN_CONTEXT": "131072",
            "XEN_KV": "int4",
            "XEN_PREFIX_CACHE_GIB": "3",
            "XEN_DRAFT_VOCAB": "0",
            "XEN_DRAFTER_CUT": "0",
            "XEN_DRAFTER_WIDE": "15",
            "XEN_DRAFTER_TREE_WIDE": "15",  # measured on a B60: 109 tokens a second on code, 95 with 23
            "XEN_DFLASH_TREE_TEMP": "1.4",
        },
        settings_32gb={"XEN_DRAFTER_TREE_WIDE": "23"},  # the maker's own pick for a B70
    ),
)


@cache
def _load_file_list(name: str) -> dict[str, BLineFiles]:
    raw = json.loads((Path(__file__).parent / "data" / name).read_text(encoding="utf-8"))
    return {
        part: BLineFiles(
            repo=raw[part]["repo"],
            revision=raw[part]["revision"],
            files=tuple(
                RuntimeAsset(
                    # Two folders of one repo can belong together as one model.
                    name=file.split("/", 1)[1] if raw[part].get("drop_top_folder") else file,
                    url=f"https://huggingface.co/{raw[part]['repo']}/resolve/{raw[part]['revision']}/{file}",
                    size=size,
                    tag=raw[part]["revision"],
                    digest=digest,
                )
                for file, size, digest in raw[part]["files"]
            ),
        )
        for part in ("model", "drafter")
    }


def bline_model(model_id: str) -> BLineModel:
    for entry in BLINE_MODELS:
        if entry.id == model_id:
            return entry
    raise BLineError(f"Unknown B-Line model {model_id!r}. Available: {', '.join(m.id for m in BLINE_MODELS)}.")


def find_bline_model_for_preset(preset: str) -> BLineModel | None:
    """Return the catalog entry owning ``preset`` (default or vision variant)."""
    if not preset:
        return None
    for entry in BLINE_MODELS:
        if entry.preset == preset or (entry.vision_preset and entry.vision_preset == preset):
            return entry
    return None


def is_vision_preset(preset: str) -> bool:
    """True when ``preset`` is a catalog-declared vision-enabled B-Line preset."""
    if not preset:
        return False
    return any(entry.vision_preset and entry.vision_preset == preset for entry in BLINE_MODELS)


def allowed_bline_presets(model: ModelConfig) -> tuple[str, ...]:
    """Return the preset names valid for ``model``."""
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None:
        return ()
    return (entry.preset, entry.vision_preset) if entry.vision_preset else (entry.preset,)


def bline_vision_preset_info(model: ModelConfig) -> dict[str, Any] | None:
    """Return UI metadata for switching a B-Line model's vision preset, or ``None``."""
    if getattr(model, "engine", "") != "bline":
        return None
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None or not entry.vision_preset:
        return None
    return {
        "preset": model.bline_preset,
        "default_preset": entry.preset,
        "vision_preset": entry.vision_preset,
        "enabled": model.bline_preset == entry.vision_preset,
        "note": entry.vision_note,
    }


def bline_vision_disabled_message(model: ModelConfig) -> str:
    """Explain how to enable images on a B-Line model without referencing mmproj."""
    vp = bline_vision_preset_info(model)
    if vp and not vp["enabled"]:
        return (
            f"Model {model.name!r} has pictures turned off on B-Line. "
            f"Switch to the {vp['vision_preset']!r} preset in Chat settings to enable pictures ({vp['note']})"
        )
    return f"Model {model.name!r} cannot read images on B-Line."


def _normalize_modalities(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    cleaned = [item.strip().lower() for item in raw if isinstance(item, str) and item.strip()]
    return list(dict.fromkeys(cleaned)) if cleaned else None


class BLineCapabilitiesCache:
    """Thread-safe persisted cache of probed B-Line ``input_modalities`` per model."""

    def __init__(self, state_dir: Path) -> None:
        self._path = Path(state_dir).expanduser() / BLINE_CAPABILITIES_FILE
        self._lock = threading.Lock()
        self._loaded = False
        self._entries: dict[str, dict[str, Any]] = {}

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._entries = self._read_disk()

    def _read_disk(self) -> dict[str, dict[str, Any]]:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            mods = _normalize_modalities(value.get("input_modalities"))
            if mods is None:
                continue
            out[key] = {
                "preset": value.get("preset") if isinstance(value.get("preset"), str) else "",
                "image": value.get("image") if isinstance(value.get("image"), str) else "",
                "build": value.get("build") if isinstance(value.get("build"), str) else "",
                "input_modalities": mods,
            }
        return out

    def _write_disk(self, data: dict[str, dict[str, Any]]) -> bool:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=f".{self._path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(data, tmp, indent=2, sort_keys=True)
            os.replace(tmp_path, self._path)
            tmp_path = None
            return True
        except OSError as exc:
            log.warning("Couldn't save probed B-Line capabilities: %s", exc)
            return False
        finally:
            if tmp_path is not None:
                with suppress(OSError):
                    tmp_path.unlink()

    def get(
        self, cfg: Config, model: ModelConfig, *, engine_build: str | None = None
    ) -> list[str] | None:
        with self._lock:
            self._ensure_loaded_locked()
            entry = self._entries.get(model.name)
            if entry is None:
                return None
            if entry["preset"] != (model.bline_preset or ""):
                return None
            if entry["image"] != (cfg.bline.image or ""):
                return None
            cur_build = engine_build.strip() if isinstance(engine_build, str) else ""
            if cur_build and entry["build"] != cur_build:
                return None
            return list(entry["input_modalities"])

    def record(
        self,
        cfg: Config,
        model: ModelConfig,
        modalities: list[str],
        *,
        engine_build: str | None = None,
    ) -> None:
        normalized = _normalize_modalities(modalities)
        if normalized is None:
            return
        cur_build = engine_build.strip() if isinstance(engine_build, str) else ""
        item = {
            "preset": model.bline_preset or "",
            "image": cfg.bline.image or "",
            "build": cur_build,
            "input_modalities": normalized,
        }
        with self._lock:
            disk = self._read_disk()
            self._loaded = True
            if disk.get(model.name) == item:
                self._entries = disk
                return
            disk[model.name] = item
            if self._write_disk(disk):
                self._entries = disk

    def invalidate(self, model_name: str) -> None:
        with self._lock:
            disk = self._read_disk()
            self._loaded = True
            disk_had = disk.pop(model_name, None) is not None
            mem_had = self._entries.pop(model_name, None) is not None
            if disk_had or (mem_had and self._path.exists()):
                if self._write_disk(disk):
                    self._entries = disk
            elif disk_had or mem_had:
                self._entries = disk


class BLineMediaError(ValueError):
    """Raised when a media attachment sent to B-Line fails policy or normalization checks."""


def _is_unsupported_media_url(url: str) -> bool:
    low = url.strip().lower()
    return low.startswith("data:video/") or low.startswith("data:audio/")


def _extract_image_part_url(part: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(data_or_link_url, safe_detail)`` from an image content part."""
    raw_url: str | None = None
    detail: str | None = None
    image_url = part.get("image_url")
    input_image = part.get("input_image")
    if isinstance(image_url, dict):
        if isinstance(image_url.get("url"), str):
            raw_url = image_url["url"]
        raw_detail = image_url.get("detail")
        if isinstance(raw_detail, str) and raw_detail in _BLINE_SAFE_IMAGE_DETAILS:
            detail = raw_detail
    elif isinstance(image_url, str):
        raw_url = image_url
    elif isinstance(input_image, dict) and isinstance(input_image.get("url"), str):
        raw_url = input_image["url"]
    elif isinstance(input_image, str):
        raw_url = input_image
    elif isinstance(part.get("url"), str):
        raw_url = part["url"]
    elif isinstance(part.get("source"), dict):
        src = part["source"]
        if src.get("type") == "url" and isinstance(src.get("url"), str):
            raw_url = src["url"]
        elif src.get("type") == "base64":
            media_type = src.get("media_type")
            data = src.get("data")
            if isinstance(media_type, str) and isinstance(data, str):
                raw_url = f"data:{media_type};base64,{data}"
    return raw_url, detail


def _validate_image_url(url: str | None) -> str:
    if not isinstance(url, str) or not url.strip():
        raise BLineMediaError("Images sent to B-Line must be base64-encoded image data URIs.")
    stripped = url.strip()
    low = stripped.lower()
    if _is_unsupported_media_url(stripped):
        raise BLineMediaError("Video and audio inputs are not supported on B-Line.")
    if low.startswith(_BLINE_MEDIA_LINK_PREFIXES):
        raise BLineMediaError(
            "Image web links are not allowed on B-Line. Send the image data directly instead."
        )
    if not _BLINE_IMAGE_DATA_URI_RE.match(stripped):
        raise BLineMediaError("Images sent to B-Line must be base64-encoded image data URIs.")
    return stripped


def check_bline_media_policy(body: dict[str, Any]) -> bool:
    """Validate media parts in a chat request for B-Line. Returns True if any image is present."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    has_images = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        if "images" in message and message["images"] is not None:
            raw_images = message["images"]
            if not isinstance(raw_images, list):
                raise BLineMediaError(
                    "Images sent to B-Line must be a list of base64-encoded image data URIs."
                )
            if raw_images:
                has_images = True
                for item in raw_images:
                    url = item if isinstance(item, str) else item.get("url") if isinstance(item, dict) else None
                    _validate_image_url(url)
        content = message.get("content")
        if isinstance(content, dict):
            ptype = str(content.get("type") or "").strip().lower()
            if (
                ptype in _BLINE_UNSUPPORTED_MEDIA_TYPES
                or any(k in content for k in _BLINE_UNSUPPORTED_MEDIA_KEYS)
                or ptype in _BLINE_IMAGE_PART_TYPES
                or "image_url" in content
                or "input_image" in content
            ):
                raise BLineMediaError("Invalid media content format for B-Line.")
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").strip().lower()
            if ptype in _BLINE_UNSUPPORTED_MEDIA_TYPES or any(
                k in part for k in _BLINE_UNSUPPORTED_MEDIA_KEYS
            ):
                raise BLineMediaError("Video and audio inputs are not supported on B-Line.")
            if ptype in _BLINE_IMAGE_PART_TYPES or "image_url" in part or "input_image" in part:
                has_images = True
                raw_url, _ = _extract_image_part_url(part)
                _validate_image_url(raw_url)
    return has_images


def _normalize_single_image_uri(
    data_uri: str,
    *,
    image_mod: Any,
    image_ops_mod: Any,
    deadline: float,
    total_bytes: int,
) -> tuple[str, int]:
    if time.monotonic() > deadline:
        raise BLineMediaError("Image validation timed out on B-Line.")
    header, sep, b64_part = data_uri.partition(",")
    if not sep or not _BLINE_IMAGE_DATA_URI_RE.match(header + ","):
        raise BLineMediaError("Images sent to B-Line must be base64-encoded image data URIs.")
    max_b64 = ((BLINE_MAX_IMAGE_BYTES + 2) // 3) * 4
    if len(b64_part) > max_b64 * 2:
        raise BLineMediaError(
            f"Image exceeds the maximum allowed size of {BLINE_MAX_IMAGE_BYTES // (1024 * 1024)} MiB."
        )
    compact = re.sub(r"\s+", "", b64_part)
    if not compact:
        raise BLineMediaError("Image data is empty or invalid.")
    if len(compact) > max_b64:
        raise BLineMediaError(
            f"Image exceeds the maximum allowed size of {BLINE_MAX_IMAGE_BYTES // (1024 * 1024)} MiB."
        )
    padding = 2 if compact.endswith("==") else 1 if compact.endswith("=") else 0
    estimated_bytes = (len(compact) * 3) // 4 - padding
    if estimated_bytes > BLINE_MAX_IMAGE_BYTES:
        raise BLineMediaError(
            f"Image exceeds the maximum allowed size of {BLINE_MAX_IMAGE_BYTES // (1024 * 1024)} MiB."
        )
    try:
        raw_bytes = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BLineMediaError("Image base64 data could not be decoded.") from exc
    if not raw_bytes:
        raise BLineMediaError("Image data is empty or invalid.")
    if len(raw_bytes) > BLINE_MAX_IMAGE_BYTES:
        raise BLineMediaError(
            f"Image exceeds the maximum allowed size of {BLINE_MAX_IMAGE_BYTES // (1024 * 1024)} MiB."
        )
    new_total = total_bytes + len(raw_bytes)
    if new_total > BLINE_MAX_TOTAL_IMAGE_BYTES:
        raise BLineMediaError(
            f"Images in a single request exceed {BLINE_MAX_TOTAL_IMAGE_BYTES // (1024 * 1024)} MiB total."
        )
    if time.monotonic() > deadline:
        raise BLineMediaError("Image validation timed out on B-Line.")
    try:
        with image_mod.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in _BLINE_ALLOWED_IMAGE_FORMATS:
                raise BLineMediaError(
                    f"Unsupported image format {fmt or 'unknown'!r} for B-Line."
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                raise BLineMediaError("Image has invalid dimensions.")
            if max(width, height) > BLINE_MAX_IMAGE_SIDE:
                raise BLineMediaError(
                    f"Image dimensions exceed the maximum side length of {BLINE_MAX_IMAGE_SIDE} px."
                )
            if width * height > BLINE_MAX_IMAGE_PIXELS:
                raise BLineMediaError(
                    f"Image exceeds the maximum pixel count of {BLINE_MAX_IMAGE_PIXELS:,} pixels."
                )
            img.load()
            if time.monotonic() > deadline:
                raise BLineMediaError("Image validation timed out on B-Line.")
            transposed = image_ops_mod.exif_transpose(img)
            if max(transposed.size) > BLINE_MAX_OUTPUT_SIDE:
                transposed.thumbnail(
                    (BLINE_MAX_OUTPUT_SIDE, BLINE_MAX_OUTPUT_SIDE),
                    image_mod.Resampling.LANCZOS,
                )
            has_alpha = transposed.mode in ("RGBA", "LA", "PA") or "transparency" in transposed.info
            is_transparent = False
            rgba = None
            if has_alpha:
                rgba = transposed.convert("RGBA")
                extrema = rgba.getchannel("A").getextrema()
                is_transparent = bool(
                    isinstance(extrema, tuple)
                    and extrema
                    and isinstance(extrema[0], (int, float))
                    and extrema[0] < 255
                )
            if time.monotonic() > deadline:
                raise BLineMediaError("Image validation timed out on B-Line.")
            buf = io.BytesIO()
            if is_transparent and rgba is not None:
                clean = image_mod.frombytes("RGBA", rgba.size, rgba.tobytes())
                clean.save(buf, format="PNG")
                out_mime = "image/png"
            else:
                rgb = transposed.convert("RGB")
                clean = image_mod.frombytes("RGB", rgb.size, rgb.tobytes())
                clean.save(buf, format="JPEG", quality=90)
                out_mime = "image/jpeg"
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:{out_mime};base64,{encoded}", new_total
    except BLineMediaError:
        raise
    except (
        image_mod.DecompressionBombError,
        image_mod.DecompressionBombWarning,
        OSError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise BLineMediaError(f"Could not decode or normalize image for B-Line: {exc}") from exc


def sanitize_bline_images(body: dict[str, Any], *, timeout_seconds: float = 5.0) -> dict[str, Any]:
    """Validate and re-encode every image in ``body`` without metadata, returning a copy."""
    if not check_bline_media_policy(body):
        return body
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise BLineMediaError("Image validation timed out on B-Line.")
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise BLineMediaError(
            "Image input on B-Line requires Pillow to validate and re-encode images."
        ) from exc

    deadline = time.monotonic() + float(timeout_seconds)
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    image_count = 0
    total_bytes = 0
    new_messages: list[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            new_messages.append(message)
            continue
        new_msg = dict(message)
        raw_images = message.get("images")
        if isinstance(raw_images, list) and raw_images:
            cleaned_images: list[Any] = []
            for item in raw_images:
                image_count += 1
                if image_count > BLINE_MAX_IMAGES_PER_REQUEST:
                    raise BLineMediaError(
                        f"Too many images in one request (maximum {BLINE_MAX_IMAGES_PER_REQUEST})."
                    )
                if isinstance(item, str):
                    uri = _validate_image_url(item)
                    norm, total_bytes = _normalize_single_image_uri(
                        uri, image_mod=Image, image_ops_mod=ImageOps, deadline=deadline, total_bytes=total_bytes
                    )
                    cleaned_images.append(norm)
                elif isinstance(item, dict):
                    uri = _validate_image_url(item.get("url") if isinstance(item.get("url"), str) else None)
                    norm, total_bytes = _normalize_single_image_uri(
                        uri, image_mod=Image, image_ops_mod=ImageOps, deadline=deadline, total_bytes=total_bytes
                    )
                    cleaned_images.append({"url": norm})
                else:
                    raise BLineMediaError("Images sent to B-Line must be base64-encoded image data URIs.")
            new_msg["images"] = cleaned_images

        content = message.get("content")
        if isinstance(content, list):
            new_content: list[Any] = []
            for part in content:
                if not isinstance(part, dict):
                    new_content.append(part)
                    continue
                ptype = str(part.get("type") or "").strip().lower()
                if ptype in _BLINE_IMAGE_PART_TYPES or "image_url" in part or "input_image" in part:
                    image_count += 1
                    if image_count > BLINE_MAX_IMAGES_PER_REQUEST:
                        raise BLineMediaError(
                            f"Too many images in one request (maximum {BLINE_MAX_IMAGES_PER_REQUEST})."
                        )
                    raw_url, detail = _extract_image_part_url(part)
                    uri = _validate_image_url(raw_url)
                    norm, total_bytes = _normalize_single_image_uri(
                        uri, image_mod=Image, image_ops_mod=ImageOps, deadline=deadline, total_bytes=total_bytes
                    )
                    new_part: dict[str, Any] = {"type": "image_url", "image_url": {"url": norm}}
                    if detail is not None:
                        new_part["image_url"]["detail"] = detail
                    new_content.append(new_part)
                else:
                    new_content.append(part)
            new_msg["content"] = new_content
        new_messages.append(new_msg)
    return {**body, "messages": new_messages}


def model_in(folder: Path) -> BLineModel:
    """The model whose files ``folder`` holds most of. The install still checks every one."""
    return max(BLINE_MODELS, key=lambda m: sum(_right_size(folder / f.name, f.size) for f in m.parts["model"].files))


def update_offered(cfg: Config) -> str:
    """The version to offer someone whose B-Line is older, or not on our list any more."""
    releases = tried_releases(cfg)
    return releases[0].version if releases and cfg.bline.image not in ("", releases[0].image) else ""


def bline_available() -> bool:
    """Whether to offer B-Line here at all. Reads the file system only."""
    return sys.platform == "linux" and Path("/dev/dri").is_dir()


def _schemas(body: dict[str, Any]) -> list[Any]:
    """Every schema B-Line takes from a chat. Its ``$ref``s start at that schema, so nothing around it may count."""

    def inside(value: Any, *keys: str) -> Any:
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    tools = [t for key in ("tools", "functions") if isinstance(body.get(key), list) for t in body[key]]
    found = [inside(t, *where) for t in tools for where in (("function", "parameters"), ("parameters",), ("input_schema",))]
    # When a call is required, B-Line puts all tools it knows into one schema. Of two definitions a later one wins.
    shared: dict[str, Any] = {}
    together: list[Any] = []
    for tool in body["tools"] if isinstance(body.get("tools"), list) else []:
        schema = inside(tool, "function", "parameters")
        if isinstance(schema, dict) and isinstance(inside(tool, "function", "name"), str):
            shared.update(schema["$defs"] if isinstance(schema.get("$defs"), dict) else {})
            together.append({key: value for key, value in schema.items() if key != "$defs"})
    found += [{"$defs": shared, "tools": together} if shared else None, inside(body, "response_format", "json_schema", "schema")]
    return found + [body.get("guided_json"), inside(body, "structured_outputs", "json")]


def endless_schema(body: dict[str, Any]) -> bool:
    """Whether a tool or answer format in a chat never gets anywhere.

    Trees and lists that hold more of themselves are fine: an object or array sits
    in between. One whose ``$ref`` or ``anyOf`` only leads back to itself isn't, and
    neither is one with more branches than anybody writes.
    """
    steps = 0
    for root in _schemas(body):
        if isinstance(root, str):
            try:
                root = json.loads(root)  # guided_json may come as text
                json.dumps(root, ensure_ascii=False).encode()  # fails on half a character, which B-Line would replace
            except (ValueError, RecursionError):
                return True  # nothing we can read, so nothing we can vouch for
        todo: list[Any] = [root]
        while todo:
            node = todo.pop()
            steps += 1
            if steps > _SCHEMA_STEPS:
                return True
            if isinstance(node, dict):
                types = node.get("type")
                if isinstance(types, list):
                    steps += len(types)
                    names = [item for item in types if isinstance(item, str)]
                    if len(set(names)) < len(names):
                        return True  # B-Line builds the whole schema below once for each entry
                # Follow only what leads on without an object or array in between.
                trail: list[tuple[dict[str, Any], tuple[int, ...]]] = [(node, ())]
                while trail:
                    at, seen = trail.pop()
                    steps += 1
                    if id(at) in seen or len(seen) > 200 or steps > _SCHEMA_STEPS:
                        return True
                    ref = at.get("$ref")
                    if isinstance(ref, str):
                        steps += ref.count("/")
                        if len(ref) > 1000:
                            return True
                    branches = _schema_refs(root, ref)
                    for key in ("anyOf", "oneOf", "allOf"):
                        if isinstance(at.get(key), list):
                            steps += len(at[key])
                            branches += at[key]
                    trail += [(b, (*seen, id(at))) for b in branches if isinstance(b, dict)]
                node = list(node.values())
            if isinstance(node, list):
                todo += [value for value in node if isinstance(value, (dict, list))]
    return False


def _schema_refs(root: Any, ref: Any) -> list[Any]:
    """Where a ``$ref`` leads. B-Line reads it in two ways: as a path, and as one name after ``#/$defs/``."""
    if not isinstance(ref, str) or not isinstance(root, dict):
        return []
    if ref == "#":
        return [root]
    _, where, name = (ref.split("/", 2) + ["", ""])[:3]
    whole = root.get(where)
    found = [whole.get(name)] if isinstance(whole, dict) else []
    path: Any = root
    for part in ref.split("/")[1:]:
        path = path.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(path, dict) else None
    if not ref.startswith("#/"):
        return []
    return found if found and found[0] is path else [*found, path]


def unfit_reason(entry: BLineModel, gpu: GPUConfig | None) -> str:
    if gpu is None:
        return "No graphics card is set up."
    if gpu.arch != Arch.BATTLEMAGE.value:
        return "B-Line only runs on Battlemage cards (B-series)."
    if (gpu.vram_mb or 0) < entry.min_vram_mb:
        return f"Needs more graphics memory. {entry.needs}."
    return ""


def pick_gpu(cfg: Config, entry: BLineModel) -> GPUConfig | None:
    enabled = [gpu for gpu in cfg.gpus if gpu.enabled]
    return next((gpu for gpu in enabled if not unfit_reason(entry, gpu)), enabled[0] if enabled else None)


def _managed_folders(cfg: Config, entry: BLineModel) -> dict[str, Path]:
    root = Path(cfg.paths.models_dir).expanduser() / "bline" / entry.id
    return {"model": root / entry.folder, "drafter": root / "drafter"}


def _folders(cfg: Config, entry: BLineModel, own: dict[str, Path] | None) -> dict[str, Path]:
    """Where each part lives: a folder the person named, the one it's already added from, or ours."""
    added = next((m for m in cfg.models if m.name == entry.id and m.engine == "bline"), None)
    where = {"model": Path(added.path), "drafter": Path(added.drafter_path)} if added and not own else {}
    return {**_managed_folders(cfg, entry), **where, **(own or {})}


def model_files(model: ModelConfig) -> list[Path]:
    """The files of an added model, by name, so nothing else in its folders is ever counted or deleted."""
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None:
        return []
    where = {"model": model.path, "drafter": model.drafter_path}
    return [
        Path(where[part]).expanduser() / item.name
        for part, files in entry.parts.items() if where[part]
        for item in files.files
    ]


# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------


def _docker(*args: str, timeout: float = 15) -> subprocess.CompletedProcess[str]:
    docker = shutil.which("docker")
    if docker is None:
        raise BLineError("B-Line needs Docker. Install Docker, then try again.")
    try:
        return subprocess.run([docker, *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BLineError("Docker didn't answer. Check that it's running, then try again.") from exc


def _check_docker() -> None:
    result = _docker("version", "--format", "{{.Server.Version}}")
    if result.returncode != 0:
        detail = (result.stderr.strip().splitlines() or ["no answer"])[-1][:200]
        raise BLineError(f"Docker is installed, but you can't use it yet: {detail}")


def docker_answers() -> bool:
    try:
        return _docker("version", "--format", "{{.Server.Version}}", timeout=5).returncode == 0
    except BLineError:
        return False


def _has_image(image: str) -> bool:
    return _docker("image", "inspect", "--format", "{{.Id}}", image).returncode == 0


def stop_container(name: str, port: int, grace_seconds: float) -> bool:
    """Stop our container if there is one. True once it's gone."""
    wait = max(1, math.ceil(grace_seconds))

    def exists() -> bool:
        found = _docker("ps", "-a", "--filter", f"name=^/{re.escape(name)}$", "--format", "{{.ID}}", timeout=5)
        if found.returncode != 0:
            raise BLineError(found.stderr.strip()[:200] or "Docker didn't answer")
        return bool(found.stdout.strip())

    try:
        if not exists():
            return True
        for _ in range(3):  # again, because a container that is only just starting can miss the first
            # Longer than Docker's own wait. Giving up sooner leaves the engine
            # on the card while we report it gone.
            _docker("stop", "-t", str(wait), name, timeout=wait + 15)
            for _ in range(12):
                if not exists():
                    return True
                time.sleep(0.25)
        _docker("rm", "-f", name)
        return not exists()
    except BLineError as exc:
        # Docker can't say, so go by the engine's own process.
        gone = not container_engine_pids({port})
        log.warning("Docker didn't confirm that %s stopped (%s); its engine is %s", name, exc, "gone" if gone else "still there")
        return gone


# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------


_BLINE_DEVICE_LOST_RE = re.compile(
    r"UR_RESULT_ERROR_DEVICE_LOST|level_zero backend failed with error:\s*20\b",
    re.IGNORECASE,
)


def bline_kernel_status(release: str | None = None) -> tuple[str, str]:
    """Return ``(status, message)`` for B-Line on a Linux kernel release.

    ``status`` is ``"no"`` (<7.0), ``"warning"`` (7.0.x, known ``DEVICE_LOST``
    under sustained Battlemage load), ``"yes"`` (>=7.1), or ``"unknown"``.
    """
    from arc_llama.platform_checks import parse_kernel_version

    rel = (release if release is not None else platform.release()).strip()
    kv = parse_kernel_version(rel)
    if kv is None:
        return "unknown", ""
    if kv < (7, 0):
        return (
            "no",
            f"Linux kernel {kv[0]}.{kv[1]} is older than B-Line's Linux 7.0 minimum; "
            "upgrade to Linux 7.3.8 or newer.",
        )
    if kv == (7, 0):
        return (
            "warning",
            "Linux kernel 7.0 can drop the GPU (UR_RESULT_ERROR_DEVICE_LOST) under "
            "sustained B-Line load on Battlemage. Move off kernel 7.0 (for example "
            "to Linux 7.3.8 or newer); no B-Line setting avoids this on 7.0.",
        )
    return "yes", ""


def bline_device_lost_line(log_text: str) -> str | None:
    """Return the first B-Line log line showing a Level Zero DEVICE_LOST crash."""
    for raw in log_text.splitlines():
        if _BLINE_DEVICE_LOST_RE.search(raw):
            return raw.strip()
    return None


def bline_device_lost_message(model_name: str, *, stopped_after: int | None = None) -> str:
    """Plain explanation for a B-Line UR_RESULT_ERROR_DEVICE_LOST crash."""
    if stopped_after is not None:
        return (
            f"B-Line model {model_name!r} hit UR_RESULT_ERROR_DEVICE_LOST "
            f"{stopped_after} times in a row, so automatic restarts stopped. "
            "On Linux kernel 7.0 the xe driver can drop the GPU under sustained load; "
            "move off kernel 7.0 (for example to Linux 7.3.8 or newer) and check "
            "dmesg for xe engine resets before starting it again."
        )
    return (
        f"B-Line model {model_name!r} stopped with UR_RESULT_ERROR_DEVICE_LOST. "
        "On Linux kernel 7.0 the xe driver can drop the GPU under sustained load; "
        "move off kernel 7.0 (for example to Linux 7.3.8 or newer) and check "
        "dmesg for xe engine resets."
    )


def describe_bline_device_lost_failure(
    model_name: str, *, log_line: str
) -> StartupFailureError:
    """Build a structured StartupFailureError for a B-Line DEVICE_LOST crash."""
    return StartupFailureError(
        "gpu_unavailable",
        bline_device_lost_message(model_name),
        "Move off Linux kernel 7.0 (for example to Linux 7.3.8 or newer) and check "
        "dmesg for xe engine resets before retrying.",
        details={"model": model_name, "log_line": log_line},
    )


def install_plan(
    cfg: Config, entry: BLineModel, *, own: dict[str, Path] | None = None, name: str = "", gpu: GPUConfig | None = None
) -> dict[str, Any]:
    """What an install would do, for the person to agree to. Asks Docker, so keep it off the event loop."""
    folders, release = _folders(cfg, entry, own), newest_release(cfg)
    name = name or entry.id
    existing = next((m for m in cfg.models if m.name == name), None)
    target_gpu = gpu or pick_gpu(cfg, entry)
    problem = "" if bline_available() else "B-Line only runs on Linux with an Intel card."
    problem = problem or unfit_reason(entry, target_gpu)
    total_gib, available_gib = host_ram_snapshot()
    if not problem and total_gib is not None and total_gib < entry.ram_gb * 0.875:  # a 32 GB PC reports a little less
        problem = f"This model needs a PC with {entry.ram_gb} GB of normal memory."
    if not problem and existing is not None and existing.engine != "bline":
        problem = f"You already have another model named {name}. Rename or remove it first."
    have_image = False
    if not problem:
        try:
            _check_docker()
            have_image = _has_image(release.image)
        except BLineError as exc:
            problem = str(exc)
    missing = sum(
        item.size
        for part, files in entry.parts.items()
        for item in files.files
        if not _right_size(folders[part] / item.name, item.size)
    ) + (0 if have_image else release.size)
    probe = Path(cfg.paths.models_dir).expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if not problem and missing and free < missing + _SPARE_DISK_BYTES:
        problem = (
            f"Not enough disk space: this needs {_gb(missing + _SPARE_DISK_BYTES)} free "
            f"and {probe} has {_gb(free)}."
        )
    low_ram_mode = False
    if existing is not None:
        low_ram_mode, _ = bline_uses_low_ram(entry, existing, total_gib, available_gib)
    else:
        emergency_gib = BLINE_EMERGENCY_RAM_RESERVE_MB / 1024.0
        low_ram_mode = (total_gib is not None and total_gib < _LOW_RAM_BELOW_GIB) or (
            available_gib is not None
            and entry.low_ram_gib < entry.default_ram_gib
            and available_gib < entry.default_ram_gib + emergency_gib
        )
    k_status, k_msg = bline_kernel_status() if sys.platform == "linux" else ("unknown", "")
    return {
        "model": entry.id,
        "display_name": entry.display_name,
        "maker": BLINE_AUTHOR,
        "version": release.version,
        "tried": release.tried,
        "image": release.image,
        "gpu_pci_slot": target_gpu.pci_slot if target_gpu is not None else None,
        "low_ram_mode": low_ram_mode,
        "kernel_status": k_status,
        "kernel_warning": k_msg if k_status == "warning" else "",
        "updates": cfg.bline.image not in ("", release.image),
        "license": BLINE_LICENSE,
        "sources": [BLINE_UPSTREAM_REPO, *(f"https://huggingface.co/{f.repo}" for f in entry.parts.values())],
        "folders": {part: str(path) for part, path in folders.items()},
        "download_bytes": missing,
        "free_bytes": free,
        "installed": existing is not None and not missing and cfg.bline.image == release.image,
        "problem": problem,
    }


def _gb(count: int) -> str:
    return f"{count / 1e9:.0f} GB"


def _right_size(path: Path, size: int) -> bool:
    try:
        return path.is_file() and not path.is_symlink() and path.stat().st_size == size
    except OSError:
        return False


def _sha256(path: Path, on_bytes: Callable[[int], None]) -> str:
    digest, done = hashlib.sha256(), 0
    with path.open("rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            digest.update(chunk)
            done += len(chunk)
            on_bytes(done)
    return digest.hexdigest()


def _state_dir(cfg: Config) -> Path:
    return Path(getattr(cfg.paths, "state_dir", None) or default_state_dir()).expanduser()


def _seen(path: Path, digest: str | None) -> list[Any]:
    """What a checked file looks like. Any write changes it, and reading this is free, unlike reading 45 GB."""
    info = path.stat()
    return [digest, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _read_checked(record: Path) -> dict[str, Any]:
    try:
        known = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return known if isinstance(known, dict) else {}


def _write_checked(record: Path, known: dict[str, Any]) -> None:
    """Remember checked files. Losing this only costs reading them once more."""
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        part = record.with_name(f"{record.name}.part")
        part.write_text(json.dumps({path: seen for path, seen in known.items() if Path(path).exists()}), encoding="utf-8")
        os.replace(part, record)
    except OSError as exc:
        log.warning("Couldn't save which B-Line files are checked: %s", exc)


def check_files(model: ModelConfig, record: Path) -> None:
    """Refuse to start on anything but the listed files. Only a file that changed since its last check is read."""
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None:
        return
    before = _read_checked(record)
    known = dict(before)
    for part, files in entry.parts.items():
        folder = Path(model.path if part == "model" else model.drafter_path).expanduser()
        try:
            _refuse_extra_files(files, folder)
        except OSError as exc:
            raise BLineError(f"Couldn't read {folder}: {exc.strerror or exc}.") from exc
        for item in files.files:
            path = folder / item.name
            try:
                seen = _seen(path, item.digest) if _right_size(path, item.size) else []
                if seen and before.get(str(path)) != seen:
                    log.info("checking %s", path)
                    seen = seen if _sha256(path, lambda _done: None) == item.digest else []
            except OSError as exc:
                raise BLineError(f"Couldn't read {path}: {exc.strerror or exc}.") from exc
            if not seen:
                raise BLineError(
                    f"{path} is missing or changed since it was checked. "
                    "If Arc Llama downloaded it, `arc-llama install-runtime --engine bline` fetches it again."
                )
            known[str(path)] = seen
    if known != before:
        _write_checked(record, known)


def _refuse_extra_files(files: BLineFiles, folder: Path) -> None:
    known = {item.name for item in files.files}
    if folder.is_dir():
        found = (p.relative_to(folder) for p in folder.rglob("*") if p.is_symlink() or not p.is_dir())
        extra = sorted(
            p.as_posix() for p in found
            if (not p.parts[0].startswith(".") or p.suffix == ".safetensors")  # B-Line loads those, hidden or not
            and p.as_posix() not in known and p.name != "SHA256SUMS"
            and p.as_posix().removesuffix(".part") not in known
        )
        if extra:
            raise BLineError(f"{folder} holds files that don't belong to this model: {', '.join(extra[:3])}.")


def fetch_files(
    files: BLineFiles, folder: Path, ctx: _Context, client: httpx.Client | None, *, label: str,
    checked: dict[str, Any] | None = None,
) -> None:
    """Make ``folder`` hold exactly the files on the list, downloading what is missing or wrong.

    Without a ``client`` nothing is written: the folder has to be right already.
    ``checked`` collects what each file looked like once it was found right.
    """
    _refuse_extra_files(files, folder)
    checked = {} if checked is None else checked

    def report(before: int, done: int, _total: int = 0) -> None:
        ctx.progress(label, before + done, files.size)
        ctx.check()

    finished = 0
    for item in files.files:
        path, on_bytes = folder / item.name, partial(report, finished)
        on_bytes(0)
        finished += item.size
        try:
            if _right_size(path, item.size):
                seen = _seen(path, item.digest)
                if _sha256(path, on_bytes) == item.digest:
                    checked[str(path)] = seen
                    continue
            if client is None:
                raise BLineError(f"{path} is missing or isn't the file B-Line lists for this model.")
            part = path.with_name(f"{path.name}.part")
            for attempt in range(3):
                try:
                    download_asset(client, item, part, on_progress=on_bytes)
                    break
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if attempt == 2:
                        raise BLineError(f"Couldn't download {item.name}: {exc}. Try again to go on from here.") from exc
                    ctx.cancel.wait(2**attempt)
                    ctx.check()
            os.replace(part, path)
            checked[str(path)] = _seen(path, item.digest)
        except RuntimeInstallError as exc:
            raise BLineError(str(exc)) from exc
        except OSError as exc:
            raise BLineError(f"Couldn't save {item.name}: {exc.strerror or exc}.") from exc


def install_bline(
    cfg: Config,
    entry: BLineModel | None = None,
    *,
    image: str = "",
    folders: dict[str, Path] | None = None,
    progress: Callable[[str, int | None, int | None], None] = lambda *_: None,
    cancel: threading.Event | None = None,
    client: httpx.Client | None = None,
) -> None:
    """Fetch the image, then every file of ``entry``. Finished files are kept, so a retry goes on.

    ``folders`` names folders of the person's own: those are checked, never written to.
    """
    ctx = _Context(
        progress=progress, log_line=lambda line: log.debug("docker: %s", line),
        cancel=cancel or threading.Event(), runner=subprocess.Popen,
    )
    _check_docker()
    image = image or newest_release(cfg).image
    try:
        if not _has_image(image):
            progress("Downloading B-Line", None, None)
            _run(ctx, [shutil.which("docker") or "docker", "pull", image], step="Downloading B-Line")
    except InstallCancelledError:
        raise
    except HarnessInstallError as exc:
        raise BLineError(str(exc)) from exc
    if entry is None:
        return
    where, managed = _folders(cfg, entry, folders), _managed_folders(cfg, entry)
    checked: dict[str, Any] = {}
    # No tokens: these repos are public, and a proxy or redirect has no business seeing one.
    with client or httpx.Client(follow_redirects=True, timeout=30.0) as http:
        for part, files in entry.parts.items():
            label = "Getting the model" if part == "model" else "Getting its helper model"
            source = http if where[part] == managed[part] else None
            fetch_files(files, where[part], ctx, source, label=label, checked=checked)
    record = _state_dir(cfg) / CHECKED_FILES
    _write_checked(record, _read_checked(record) | checked)


def _our_files(cfg: Config) -> list[Path]:
    """What we put on this PC for B-Line, apart from its image: downloads, finished or not, and its cache and keys."""
    models_dir = Path(cfg.paths.models_dir).expanduser()
    real = models_dir.resolve()
    found = [
        folder / f"{item.name}{ending}"
        for entry in BLINE_MODELS
        for part, folder in _managed_folders(cfg, entry).items()
        if folder.resolve() == real / folder.relative_to(models_dir)  # a link to another folder isn't ours to empty
        for item in entry.parts[part].files
        for ending in ("", ".part")
    ]
    state = _state_dir(cfg)
    found += [path for name in ("bline-cache", "bline-keys") if not (state / name).is_symlink() for path in (state / name).rglob("*")]
    return [
        path
        for path in [*found, state / CHECKED_FILES, state / BLINE_CAPABILITIES_FILE]
        if path.is_file() or path.is_symlink()
    ]


def removable_bytes(cfg: Config) -> int:
    """How much ``remove_bline`` would free. 0 while a model still needs B-Line, or when there is nothing."""
    if any(model.engine == "bline" for model in cfg.models):
        return 0
    size = 0
    for path in _our_files(cfg):
        with suppress(OSError):
            size += path.lstat().st_size
    image = next((release.size for release in BLINE_RELEASES if release.image == cfg.bline.image), 0)
    return size + (image or (BLINE_RELEASES[0].size if cfg.bline.image else 0))


def remove_image(image: str) -> bool:
    """Remove a B-Line image by its exact name, never by force. True once it's gone."""
    if not image.startswith("ghcr.io/nxtlvlyt/b-line@sha256:"):
        return True  # not one we ever installed
    try:
        _check_docker()  # a Docker that is off says "no such image" too
        return not _has_image(image) or _docker("image", "rm", image, timeout=60).returncode == 0
    except BLineError:
        return False


def remove_bline(cfg: Config) -> list[str]:
    """Take B-Line off this PC again, and say what stayed. Docker, and folders of the person's own, are never touched."""
    if any(model.engine == "bline" for model in cfg.models):
        raise BLineError("A model still runs on B-Line. Delete it first.")
    images = {cfg.bline.image, *(release.image for release in _all_releases(cfg))} - {""}
    kept = [f"the image {image}, which Docker kept" for image in sorted(images) if not remove_image(image)]
    if not kept:
        cfg.bline.image = ""
    files = _our_files(cfg)
    for path in files:
        try:
            path.unlink()
        except OSError:
            kept.append(str(path))
    # rmdir only takes empty folders, so anything we don't know stays.
    roots = [Path(cfg.paths.models_dir).expanduser() / "bline", *(_state_dir(cfg) / name for name in ("bline-cache", "bline-keys"))]
    for root in (root for root in roots if not root.is_symlink()):
        for folder in sorted((p for p in root.rglob("*") if p.is_dir() and not p.is_symlink()), reverse=True):
            with suppress(OSError):
                folder.rmdir()
        with suppress(OSError):
            root.rmdir()
    return kept + [str(root) for root in roots if root.is_dir()]


def register_bline_model(
    cfg: Config, entry: BLineModel, *, name: str = "", folders: dict[str, Path] | None = None,
    gpu: GPUConfig, port: int | None = None,
) -> ModelConfig:
    """Add the model to ``cfg``. A name that is taken is refused, never overwritten."""
    name = name or entry.id
    if any(m.name == name for m in cfg.models):
        raise BLineError(f"You already have a model named {name}.")
    where = _folders(cfg, entry, folders)
    model = ModelConfig(
        name=name,
        path=str(where["model"]),
        port=port or _next_free_port({m.port for m in cfg.models}),
        gpu_pci_slot=gpu.pci_slot,
        display_name=entry.display_name,
        engine="bline",
        drafter_path=str(where["drafter"]),
        bline_preset=entry.preset,
    )
    cfg.models.append(model)
    return model


class BLineInstaller:
    """The one install job a server runs. It outlives the page that started it."""

    def __init__(self, cfg: Config, finish: Callable[[BLineModel, str], Any],
                 install: Callable[..., None] = install_bline) -> None:
        self.cfg = cfg
        self._finish = finish
        self._install = install
        self._cancel = threading.Event()
        self.preparing = False
        self.removing = False
        self._task: asyncio.Task[None] | None = None
        self.state: dict[str, Any] = {"status": "idle"}

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, entry: BLineModel, image: str) -> None:
        if self.running or self.removing:
            raise BLineError("B-Line is being removed." if self.removing else "B-Line is already being installed.")
        self._cancel.clear()
        self.state = {"status": "running", "model": entry.id, "step": "Starting", "done": None, "total": None}
        self._task = asyncio.create_task(self._work(entry, image))

    def cancel(self) -> bool:
        if not self.running:
            return False
        self._cancel.set()
        return True

    async def _work(self, entry: BLineModel, image: str) -> None:
        def progress(step: str, done: int | None, total: int | None) -> None:
            self.state.update(step=step, done=done, total=total)

        try:
            await asyncio.to_thread(self._install, self.cfg, entry, image=image, progress=progress, cancel=self._cancel)
            await self._finish(entry, image)
        except InstallCancelledError:
            self.state = {"status": "cancelled", "model": entry.id}
        except Exception as exc:  # noqa: BLE001 - every failure is shown on the job
            log.warning("B-Line install failed: %s", exc)
            self.state = {"status": "error", "model": entry.id, "error": str(exc)[:500]}
        else:
            self.state = {"status": "done", "model": entry.id}

    async def shutdown(self) -> None:
        if self.cancel() and self._task is not None:
            await self._task


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


def write_key_file(path: Path, token: str) -> None:
    """Write the engine's key where only this user can read it."""
    if not token:
        raise BLineError("B-Line never starts without a key.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    if path.is_dir():
        # Docker makes an empty folder here when it starts without the key file.
        path.rmdir()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(token)


def _dri_group_ids() -> list[int]:
    """Groups that own the card's device files, for a container that runs as this user."""
    try:
        return sorted({node.stat().st_gid for node in Path("/dev/dri").glob("*") if not node.is_dir()})
    except OSError:
        return []


def _host_ram_gib() -> float | None:
    mem = host_memory_mb()
    return mem[0] / 1024.0 if mem is not None else None


_DEFAULT_HOST_RAM_GIB = _host_ram_gib


def host_ram_snapshot() -> tuple[float | None, float | None]:
    """Return ``(total_gib, available_gib)`` without mixing mocked totals and live /proc."""
    if _host_ram_gib is not _DEFAULT_HOST_RAM_GIB:
        return _host_ram_gib(), None
    mem = host_memory_mb()
    if mem is None:
        return None, None
    return mem[0] / 1024.0, mem[1] / 1024.0


def _prefix_cache_extra_gib(entry: BLineModel, model: ModelConfig, *, low_ram_active: bool) -> float:
    raw = model.env.get("XEN_PREFIX_CACHE_GIB")
    if raw is None:
        return 0.0
    try:
        requested = float(raw.strip())
    except ValueError:
        return 0.0
    if not math.isfinite(requested) or requested <= 0:
        return 0.0
    baseline_raw = entry.settings.get("XEN_PREFIX_CACHE_GIB")
    if low_ram_active:
        baseline = float(BLINE_LOW_RAM_SETTINGS["XEN_PREFIX_CACHE_GIB"])
    elif baseline_raw is not None:
        baseline = float(baseline_raw)
    else:
        baseline = 8.0
    return max(0.0, requested - baseline)


def bline_uses_low_ram(
    entry: BLineModel,
    model: ModelConfig,
    total_gib: float | None,
    available_gib: float | None,
) -> tuple[bool, bool]:
    """Return ``(low_ram_active, forced_full_ram)`` for a B-Line model launch."""
    if "XEN_PLE_RESIDENT" in model.env:
        override = model.env["XEN_PLE_RESIDENT"].strip()
        if override == "0":
            return True, False
        # "1" or any non-canonical value skips injecting XEN_PLE_RESIDENT=0 in
        # build_bline_launch_plan, so validate conservatively as full-RAM.
        return False, True
    emergency_gib = BLINE_EMERGENCY_RAM_RESERVE_MB / 1024.0
    auto_low = (total_gib is not None and total_gib < _LOW_RAM_BELOW_GIB) or (
        available_gib is not None
        and entry.low_ram_gib < entry.default_ram_gib
        and available_gib < entry.default_ram_gib + emergency_gib
    )
    return auto_low, False


def check_bline_memory_fit(
    model: ModelConfig,
    gpu: GPUConfig,
    *,
    plan: LaunchPlan | None = None,
) -> None:
    """Validate GPU VRAM and host RAM budgets for a B-Line preset before loading."""
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None:
        return
    if gpu.vram_mb and gpu.vram_mb < entry.min_vram_mb:
        raise StartupFailureError(
            "out_of_memory",
            f"B-Line model {model.name!r} needs at least {entry.min_vram_mb / 1024:.0f} GiB of GPU memory, "
            f"but GPU {gpu.pci_slot} has {gpu.vram_mb / 1024:.1f} GiB.",
            "Choose a GPU with enough VRAM for this B-Line preset, or pick a smaller model.",
            details={
                "model": model.name,
                "gpu": gpu.pci_slot,
                "required_vram_mb": entry.min_vram_mb,
                "available_vram_mb": gpu.vram_mb,
            },
        )
    total_gib, available_gib = host_ram_snapshot()
    if total_gib is not None and total_gib < entry.ram_gb * 0.875:
        raise StartupFailureError(
            "out_of_memory",
            f"B-Line model {model.name!r} needs a PC with at least {entry.ram_gb} GB of system RAM "
            f"(this PC has {total_gib:.1f} GiB).",
            "Use a model that fits this PC's system memory.",
            details={
                "model": model.name,
                "required_ram_gb": entry.ram_gb,
                "total_ram_gib": round(total_gib, 1),
            },
        )
    if plan is not None and plan.bline_low_ram is not None:
        low_ram_active = plan.bline_low_ram
        forced_full = not low_ram_active and "XEN_PLE_RESIDENT" in model.env
    else:
        low_ram_active, forced_full = bline_uses_low_ram(entry, model, total_gib, available_gib)
    emergency_gib = BLINE_EMERGENCY_RAM_RESERVE_MB / 1024.0
    extra_cache_gib = _prefix_cache_extra_gib(entry, model, low_ram_active=low_ram_active)
    needed_gib = (
        (entry.low_ram_gib if low_ram_active else entry.default_ram_gib)
        + extra_cache_gib
        + emergency_gib
    )
    if available_gib is not None and available_gib < needed_gib:
        low_needed_gib = (
            entry.low_ram_gib
            + _prefix_cache_extra_gib(entry, model, low_ram_active=True)
            + emergency_gib
        )
        if (
            not low_ram_active
            and entry.low_ram_gib < entry.default_ram_gib
            and available_gib >= low_needed_gib
        ):
            raise StartupFailureError(
                "out_of_memory",
                f"Not enough free RAM to load {model.name!r} in full-RAM mode "
                f"({available_gib:.1f} GiB free, needs ~{needed_gib:.1f} GiB).",
                "Use B-Line's low-RAM settings (XEN_PLE_RESIDENT=0 and XEN_PREFIX_CACHE_GIB=3), "
                "or clear XEN_PLE_RESIDENT from this model's runtime environment.",
                details={
                    "model": model.name,
                    "available_ram_gib": round(available_gib, 1),
                    "required_ram_gib": round(needed_gib, 1),
                    "suggest_low_ram": True,
                    "low_ram_env": dict(BLINE_LOW_RAM_SETTINGS),
                    "forced_full_ram": forced_full,
                },
            )
        raise StartupFailureError(
            "out_of_memory",
            f"Not enough free RAM to load {model.name!r} "
            f"({available_gib:.1f} GiB free, needs at least ~{needed_gib:.1f} GiB including headroom).",
            "Close other memory-heavy programs before loading this B-Line model.",
            details={
                "model": model.name,
                "available_ram_gib": round(available_gib, 1),
                "required_ram_gib": round(needed_gib, 1),
                "suggest_low_ram": False,
            },
        )


def build_bline_launch_plan(
    cfg: Config, model: ModelConfig, gpu: GPUConfig, *, host: str = "127.0.0.1", to_start: bool = True
) -> LaunchPlan:
    """The docker command for one B-Line model. Raises BLineError when it can't run here.

    Without ``to_start`` it may name a version that is refused, so that one left running can still be stopped.
    """
    from arc_llama.launcher import LaunchPlan

    if sys.platform != "linux":
        raise BLineError("B-Line only runs on Linux.")
    docker = shutil.which("docker")
    if docker is None:
        raise BLineError("B-Line needs Docker. Install Docker, then try again.")
    if not cfg.bline.image:
        raise BLineError("B-Line isn't installed yet. Install it from the Discover page.")
    if to_start and cfg.bline.image not in {release.image for release in tried_releases(cfg)}:
        raise BLineError(
            "This B-Line version isn't one Arc Llama has tried, or it was withdrawn. Press Update B-Line on the "
            "Discover page, or run `arc-llama install-runtime --engine bline`."
        )
    entry = find_bline_model_for_preset(model.bline_preset)
    if entry is None:
        raise BLineError(f"B-Line has no settings named {model.bline_preset!r} here. Remove this model and add it again.")

    state_dir = _state_dir(cfg)
    # Two Arc Llamas on one PC must never stop each other's container.
    owner = hashlib.sha256(str(state_dir.resolve()).encode()).hexdigest()[:8]
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", model.name).strip("-") or "model"
    container = f"arc-llama-bline-{slug}-{model.port}-{owner}"
    key_file = state_dir / "bline-keys" / f"{container}.key"
    cache_dir = state_dir / "bline-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir = f"/models/models/{entry.folder}"
    vision_on = bool(entry.vision_preset and model.bline_preset == entry.vision_preset)
    settings = {
        "HOME": "/models",
        "XEN_HOST": "0.0.0.0",  # inside the container; the port is published on this PC only
        "XEN_PORT": str(model.port),
        "XEN_SERVED_NAME": model.name,
        "XEN_MODEL_ENV": "" if entry.settings else model.bline_preset,
        "XEN_MODEL": model_dir,
        "XEN_DRAFTER_MODEL": "/models/drafter",
        # Enable vision only for the explicit vision preset; links and video always stay off.
        "XEN_VISION": "1" if vision_on else "0",
        "XEN_MEDIA_URLS": "0",
        "XEN_VISION_FFMPEG": "",
        # B-Line counts the cards itself, before SYCL's own filter applies.
        "ZE_AFFINITY_MASK": str(gpu.sycl_index),
    }
    defaults = {**entry.settings, **(entry.settings_32gb if (gpu.vram_mb or 0) >= 30_000 else {})}
    total_gib, available_gib = host_ram_snapshot()
    low_ram_active, _ = bline_uses_low_ram(entry, model, total_gib, available_gib)
    if low_ram_active:
        defaults |= BLINE_LOW_RAM_SETTINGS  # their advice for PCs with less memory
    settings |= {k: v for k, v in defaults.items() if k not in model.env}  # the model's own env still wins
    argv = [
        docker, "run", "--rm", "--init", "--pull=never", "--name", container,
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--ulimit", "memlock=-1",
        "--ulimit", "core=0",  # a crash dump would hold chats and the key
        "--device", "/dev/dri", "--user", f"{os.getuid()}:{os.getgid()}",
        "-p", f"{host}:{model.port}:{model.port}",
        "-v", f"{Path(model.path).expanduser()}:{model_dir}:ro",
        "-v", f"{Path(model.drafter_path).expanduser()}:/models/drafter:ro",
        "-v", f"{key_file}:/run/xen/api-key:ro",
        "-v", f"{cache_dir}:/opt/xenithium/.cache",
    ]
    for gid in _dri_group_ids():
        argv += ["--group-add", str(gid)]
    for name in model.env:
        if name not in settings:
            argv += ["-e", name]  # by name only: docker takes the value from env, so no secret shows in a process list
    for name, value in settings.items():
        argv += ["-e", f"{name}={value}"]
    argv += [cfg.bline.image, "scripts/start-server.sh", "--api-key-file", "/run/xen/api-key"]
    backend_url = f"http://{host}:{model.port}"
    return LaunchPlan(
        argv=argv,
        env={**os.environ, **model.env},
        backend_url=backend_url,
        health_url=f"{backend_url}/health",
        # Without the shared lock it still needs one of its own, so a second Arc Llama leaves it alone.
        resident_lock_path=state_dir / "llama-server.lock" if cfg.server.single_resident else key_file.with_suffix(".lock"),
        gpu_pci_slot=gpu.pci_slot,
        gpu_name=gpu.name,
        auth_token=secrets.token_urlsafe(32),
        accept_empty_health=True,
        container=container,
        key_file=key_file,
        host_ram_reserve_mb=BLINE_EMERGENCY_RAM_RESERVE_MB,
        bline_low_ram=low_ram_active,
    )
