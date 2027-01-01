"""Detect and refresh GPU entries when cards are swapped, moved, added, or removed."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from arc_llama.arch import Arch, Backend
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.detect import DetectedGPU

_VRAM_SUFFIX_RE = re.compile(r"\s*\(VRAM[^)]*\)", re.IGNORECASE)


def normalize_gpu_name(name: str) -> str:
    """Strip Windows/table VRAM annotations and normalize whitespace/case for comparison."""
    cleaned = _VRAM_SUFFIX_RE.sub("", name or "")
    return " ".join(cleaned.lower().split())


def _slot_key(slot: str) -> str:
    return (slot or "").strip().lower()


def _valid_device_id(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _arch_value(det: DetectedGPU) -> str:
    return det.arch.value if hasattr(det.arch, "value") else str(det.arch)


def same_gpu(configured: GPUConfig, detected: DetectedGPU) -> bool:
    """Return True when a configured GPU entry describes the same card model as ``detected``."""
    cfg_did = _valid_device_id(configured.device_id)
    det_did = _valid_device_id(getattr(detected, "device_id", None))
    if cfg_did is not None and det_did is not None:
        return cfg_did == det_did
    if (configured.arch or "").lower() != _arch_value(detected).lower():
        return False
    cfg_name = normalize_gpu_name(configured.name)
    det_name = normalize_gpu_name(detected.name)
    if cfg_name and det_name:
        return cfg_name == det_name
    return True


@dataclass
class GPUChangeReport:
    """Differences between configured ``[[gpus]]`` and currently detected Intel GPUs."""

    swapped: list[tuple[GPUConfig, DetectedGPU]] = field(default_factory=list)
    moved: list[tuple[GPUConfig, DetectedGPU]] = field(default_factory=list)
    gone: list[GPUConfig] = field(default_factory=list)
    added: list[DetectedGPU] = field(default_factory=list)
    split_cleared: list[str] = field(default_factory=list)
    backfilled_device_ids: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(self.swapped or self.moved or self.gone or self.added or self.split_cleared)

    @property
    def has_warnings(self) -> bool:
        return bool(self.swapped or self.moved or self.gone)

    def warning_lines(self) -> list[str]:
        """Short user-facing lines describing missing, swapped, or moved GPUs."""
        lines: list[str] = []
        for old, det in self.swapped:
            old_label = old.name or old.arch or "unknown GPU"
            det_label = det.name or _arch_value(det)
            lines.append(
                f"GPU at {old.pci_slot} changed from {old_label} to {det_label}. "
                "Run `arc-llama gpus --refresh` to update the config without losing model settings."
            )
        for old, det in self.moved:
            label = det.name or old.name or old.arch or "GPU"
            lines.append(
                f"GPU {label} moved from {old.pci_slot} to {det.pci_slot}. "
                "Run `arc-llama gpus --refresh` to update the config without losing model settings."
            )
        for old in self.gone:
            old_label = old.name or old.arch or "GPU"
            lines.append(
                f"Configured GPU {old_label} at {old.pci_slot} was not detected. "
                "Run `arc-llama gpus --refresh` to update the config without losing model settings."
            )
        return lines

    def summary_lines(self) -> list[str]:
        """Human-readable summary lines for ``arc-llama gpus --refresh``."""
        lines: list[str] = []
        for old, det in self.swapped:
            lines.append(
                f"Updated {old.pci_slot}: {old.name or old.arch} -> {det.name or _arch_value(det)}"
            )
        for old, det in self.moved:
            lines.append(
                f"Moved {det.name or old.name or old.arch}: {old.pci_slot} -> {det.pci_slot}"
            )
        for old in self.gone:
            lines.append(f"Removed missing GPU {old.name or old.arch} ({old.pci_slot})")
        for det in self.added:
            lines.append(f"Added GPU {det.name or _arch_value(det)} ({det.pci_slot}, disabled)")
        for model_name in self.split_cleared:
            lines.append(
                f"Cleared multi-GPU split settings on {model_name} because a participating GPU was removed."
            )
        return lines


def detect_gpu_changes(
    configured: list[GPUConfig],
    detected: list[DetectedGPU],
) -> GPUChangeReport:
    """Compare configured GPUs with detected GPUs without mutating either list.

    Empty detection is treated as inconclusive so a transient detection failure
    never reports every configured card as missing.
    """
    report = GPUChangeReport()
    if not detected:
        return report

    det_by_slot = {_slot_key(g.pci_slot): g for g in detected}
    claimed_slots: set[str] = set()
    unmatched_cfg: list[GPUConfig] = []

    for old in configured:
        det = det_by_slot.get(_slot_key(old.pci_slot))
        if det is not None:
            claimed_slots.add(_slot_key(det.pci_slot))
            if not same_gpu(old, det):
                report.swapped.append((old, det))
        else:
            unmatched_cfg.append(old)

    remaining_det = [g for g in detected if _slot_key(g.pci_slot) not in claimed_slots]
    used_det_slots: set[str] = set()

    for old in unmatched_cfg:
        candidates = [
            g
            for g in remaining_det
            if _slot_key(g.pci_slot) not in used_det_slots and same_gpu(old, g)
        ]
        if candidates:
            # Prefer a candidate with matching VRAM when identical card models exist.
            candidates.sort(
                key=lambda g: (0 if (old.vram_mb is not None and g.vram_mb == old.vram_mb) else 1)
            )
            chosen = candidates[0]
            used_det_slots.add(_slot_key(chosen.pci_slot))
            report.moved.append((old, chosen))
        else:
            report.gone.append(old)

    report.added = [g for g in remaining_det if _slot_key(g.pci_slot) not in used_det_slots]
    return report


def _mark_tune_stale(model: ModelConfig) -> None:
    if model.tune_state in ("tuned", "failed"):
        model.tune_state = "untuned"
        model.tune_fingerprint = ""
        model.tuned_at = None
        model.tune_error = ""


def _pick_primary_gpu(gpus: list[GPUConfig]) -> GPUConfig | None:
    if not gpus:
        return None
    enabled = [g for g in gpus if g.enabled]
    if enabled:
        return enabled[0]
    candidates: list[tuple[int, int]] = []
    for index, g in enumerate(gpus):
        try:
            arch = Arch(g.arch)
        except ValueError:
            arch = Arch.UNKNOWN
        if arch in (Arch.BATTLEMAGE, Arch.ALCHEMIST) and g.vram_mb:
            candidates.append((index, g.vram_mb))
    chosen = gpus[max(candidates, key=lambda pair: pair[1])[0]] if candidates else gpus[0]
    chosen.enabled = True
    return chosen


def _remap_split_gpus(
    model: ModelConfig,
    slot_map: dict[str, str],
    gone_keys: set[str],
) -> tuple[bool, bool]:
    """Remap ``recipe.split_gpus`` using case-insensitive slot keys.

    Returns ``(changed, cleared_invalid_split)``. If a gone slot collapses the
    split below two unique GPUs or excludes the reassigned ``model.gpu_pci_slot``,
    clears ``split_gpus``, ``tensor_split``, and ``split_mode`` so the model
    remains valid on a single GPU.
    """
    recipe = model.recipe
    if not isinstance(recipe, dict):
        return False, False
    split_gpus = recipe.get("split_gpus")
    if not isinstance(split_gpus, list) or not split_gpus:
        return False, False
    changed = False
    removed_any = False
    updated: list[str] = []
    seen: set[str] = set()
    for raw_slot in split_gpus:
        if not isinstance(raw_slot, str):
            changed = True
            removed_any = True
            continue
        key = _slot_key(raw_slot)
        if key in slot_map:
            new_slot = slot_map[key]
            if new_slot != raw_slot:
                changed = True
            target_key = _slot_key(new_slot)
            if target_key not in seen:
                seen.add(target_key)
                updated.append(new_slot)
            else:
                changed = True
        elif key in gone_keys:
            changed = True
            removed_any = True
        else:
            if key not in seen:
                seen.add(key)
                updated.append(raw_slot)
            else:
                changed = True
    model_slot_key = _slot_key(model.gpu_pci_slot)
    raw_tensor_split = recipe.get("tensor_split")
    tensor_mismatch = (
        isinstance(raw_tensor_split, list) and len(raw_tensor_split) != len(updated)
    )
    if (removed_any and (len(updated) < 2 or model_slot_key not in seen or tensor_mismatch)) or (
        len(updated) < 2 and raw_tensor_split is not None
    ):
        recipe.pop("split_gpus", None)
        recipe.pop("tensor_split", None)
        recipe.pop("split_mode", None)
        return True, True
    if changed:
        if updated:
            recipe["split_gpus"] = updated
        else:
            recipe.pop("split_gpus", None)
            recipe.pop("tensor_split", None)
            recipe.pop("split_mode", None)
            return True, True
    return changed, False


def refresh_config_gpus(cfg: Config, detected: list[DetectedGPU]) -> GPUChangeReport:
    """Update ``cfg.gpus`` and remap affected models while preserving model settings.

    Returns an empty report without mutating ``cfg`` when ``detected`` is empty.
    """
    report = detect_gpu_changes(cfg.gpus, detected)
    if not detected:
        return report

    det_by_slot = {_slot_key(g.pci_slot): g for g in detected}
    swapped_map = {_slot_key(old.pci_slot): det for old, det in report.swapped}
    moved_map = {_slot_key(old.pci_slot): det for old, det in report.moved}
    gone_keys = {_slot_key(old.pci_slot) for old in report.gone}

    new_gpus: list[GPUConfig] = []
    stale_keys: set[str] = set()
    slot_remap: dict[str, str] = {}

    for old in cfg.gpus:
        old_key = _slot_key(old.pci_slot)
        if old_key in gone_keys:
            continue
        if old_key in swapped_map:
            det = swapped_map[old_key]
            new_gpus.append(
                GPUConfig(
                    pci_slot=old.pci_slot,
                    sycl_index=det.sycl_index_hint,
                    arch=_arch_value(det),
                    vram_mb=det.vram_mb,
                    enabled=old.enabled,
                    name=det.name,
                    backend=old.backend,
                    vulkan_index=None,
                    device_id=_valid_device_id(getattr(det, "device_id", None)),
                )
            )
            stale_keys.add(old_key)
        elif old_key in moved_map:
            det = moved_map[old_key]
            new_gpus.append(
                GPUConfig(
                    pci_slot=det.pci_slot,
                    sycl_index=det.sycl_index_hint,
                    arch=_arch_value(det),
                    vram_mb=det.vram_mb,
                    enabled=old.enabled,
                    name=det.name,
                    backend=old.backend,
                    vulkan_index=None,
                    device_id=_valid_device_id(getattr(det, "device_id", None)),
                )
            )
            slot_remap[old_key] = det.pci_slot
            # compute_fingerprint includes gpu.pci_slot, so moved cards need a fresh tune.
            stale_keys.add(old_key)
        else:
            det = det_by_slot[old_key]
            det_did = _valid_device_id(getattr(det, "device_id", None))
            if _valid_device_id(old.device_id) is None and det_did is not None:
                report.backfilled_device_ids = True
            new_gpus.append(
                GPUConfig(
                    pci_slot=old.pci_slot,
                    # Preserve user-pinned sycl_index on unchanged slots.
                    sycl_index=old.sycl_index,
                    arch=_arch_value(det),
                    vram_mb=det.vram_mb,
                    enabled=old.enabled,
                    name=det.name,
                    backend=old.backend,
                    vulkan_index=old.vulkan_index,
                    device_id=det_did,
                )
            )

    for det in report.added:
        new_gpus.append(
            GPUConfig(
                pci_slot=det.pci_slot,
                sycl_index=det.sycl_index_hint,
                arch=_arch_value(det),
                vram_mb=det.vram_mb,
                enabled=False,
                name=det.name,
                backend=Backend.SYCL.value,
                vulkan_index=None,
                device_id=_valid_device_id(getattr(det, "device_id", None)),
            )
        )

    cfg.gpus = new_gpus
    needs_reassign = any(_slot_key(m.gpu_pci_slot) in gone_keys for m in cfg.models)
    primary = _pick_primary_gpu(cfg.gpus) if needs_reassign else None

    for model in cfg.models:
        mark_stale = False
        orig_key = _slot_key(model.gpu_pci_slot)
        raw_split = (model.recipe or {}).get("split_gpus") if isinstance(model.recipe, dict) else None
        orig_split_keys = [
            _slot_key(s) for s in raw_split if isinstance(s, str)
        ] if isinstance(raw_split, list) else []
        if orig_key in stale_keys or any(k in stale_keys for k in orig_split_keys):
            mark_stale = True
        if orig_key in slot_remap:
            model.gpu_pci_slot = slot_remap[orig_key]
        elif orig_key in gone_keys and primary is not None:
            model.gpu_pci_slot = primary.pci_slot
            mark_stale = True
        _changed, cleared = _remap_split_gpus(model, slot_remap, gone_keys)
        if cleared or any(k in gone_keys for k in orig_split_keys):
            mark_stale = True
        if cleared:
            report.split_cleared.append(model.name)
        if mark_stale:
            _mark_tune_stale(model)

    return report
