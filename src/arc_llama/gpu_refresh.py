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


def _valid_device_id(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def same_gpu(configured: GPUConfig, detected: DetectedGPU) -> bool:
    """Return True when a configured GPU entry describes the same card model as ``detected``."""
    cfg_did = _valid_device_id(configured.device_id)
    det_did = _valid_device_id(getattr(detected, "device_id", None))
    if cfg_did is not None and det_did is not None:
        return cfg_did == det_did
    det_arch = detected.arch.value if hasattr(detected.arch, "value") else str(detected.arch)
    if (configured.arch or "").lower() != det_arch.lower():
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

    @property
    def has_changes(self) -> bool:
        return bool(self.swapped or self.moved or self.gone or self.added)

    @property
    def has_warnings(self) -> bool:
        return bool(self.swapped or self.moved or self.gone)

    def warning_lines(self) -> list[str]:
        """Short user-facing lines describing missing, swapped, or moved GPUs."""
        lines: list[str] = []
        for old, det in self.swapped:
            old_label = old.name or old.arch or "unknown GPU"
            det_label = det.name or (det.arch.value if hasattr(det.arch, "value") else str(det.arch))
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
                f"Updated {old.pci_slot}: {old.name or old.arch} -> {det.name or det.arch.value}"
            )
        for old, det in self.moved:
            lines.append(
                f"Moved {det.name or old.name or old.arch}: {old.pci_slot} -> {det.pci_slot}"
            )
        for old in self.gone:
            lines.append(f"Removed missing GPU {old.name or old.arch} ({old.pci_slot})")
        for det in self.added:
            lines.append(f"Added GPU {det.name or det.arch.value} ({det.pci_slot}, disabled)")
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

    det_by_slot = {g.pci_slot: g for g in detected}
    claimed_slots: set[str] = set()
    unmatched_cfg: list[GPUConfig] = []

    for old in configured:
        det = det_by_slot.get(old.pci_slot)
        if det is not None:
            claimed_slots.add(det.pci_slot)
            if not same_gpu(old, det):
                report.swapped.append((old, det))
        else:
            unmatched_cfg.append(old)

    remaining_det = [g for g in detected if g.pci_slot not in claimed_slots]
    used_det_slots: set[str] = set()

    for old in unmatched_cfg:
        candidates = [
            g for g in remaining_det if g.pci_slot not in used_det_slots and same_gpu(old, g)
        ]
        if candidates:
            # Prefer a candidate with matching VRAM when identical card models exist.
            candidates.sort(
                key=lambda g: (0 if (old.vram_mb is not None and g.vram_mb == old.vram_mb) else 1)
            )
            chosen = candidates[0]
            used_det_slots.add(chosen.pci_slot)
            report.moved.append((old, chosen))
        else:
            report.gone.append(old)

    report.added = [g for g in remaining_det if g.pci_slot not in used_det_slots]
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


def _arch_value(det: DetectedGPU) -> str:
    return det.arch.value if hasattr(det.arch, "value") else str(det.arch)


def _remap_split_gpus(model: ModelConfig, slot_map: dict[str, str], gone_slots: set[str]) -> bool:
    recipe = model.recipe
    if not isinstance(recipe, dict) or not recipe.get("split_gpus"):
        return False
    split_gpus = recipe.get("split_gpus")
    if not isinstance(split_gpus, list):
        return False
    changed = False
    updated: list[str] = []
    for slot in split_gpus:
        if slot in slot_map:
            new_slot = slot_map[slot]
            if new_slot != slot:
                changed = True
            updated.append(new_slot)
        elif slot in gone_slots:
            changed = True
        else:
            updated.append(slot)
    if changed:
        if updated:
            recipe["split_gpus"] = updated
        else:
            recipe.pop("split_gpus", None)
    return changed


def refresh_config_gpus(cfg: Config, detected: list[DetectedGPU]) -> GPUChangeReport:
    """Update ``cfg.gpus`` and remap affected models while preserving model settings.

    Returns an empty report without mutating ``cfg`` when ``detected`` is empty.
    """
    report = detect_gpu_changes(cfg.gpus, detected)
    if not detected:
        return report

    det_by_slot = {g.pci_slot: g for g in detected}
    swapped_map = {old.pci_slot: det for old, det in report.swapped}
    moved_map = {old.pci_slot: det for old, det in report.moved}
    gone_slots = {old.pci_slot for old in report.gone}

    new_gpus: list[GPUConfig] = []
    stale_slots: set[str] = set()
    slot_remap: dict[str, str] = {}

    for old in cfg.gpus:
        if old.pci_slot in gone_slots:
            continue
        if old.pci_slot in swapped_map:
            det = swapped_map[old.pci_slot]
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
            stale_slots.add(old.pci_slot)
        elif old.pci_slot in moved_map:
            det = moved_map[old.pci_slot]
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
            slot_remap[old.pci_slot] = det.pci_slot
        else:
            det = det_by_slot[old.pci_slot]
            new_gpus.append(
                GPUConfig(
                    pci_slot=old.pci_slot,
                    sycl_index=det.sycl_index_hint,
                    arch=_arch_value(det),
                    vram_mb=det.vram_mb,
                    enabled=old.enabled,
                    name=det.name,
                    backend=old.backend,
                    vulkan_index=old.vulkan_index,
                    device_id=_valid_device_id(getattr(det, "device_id", None)),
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
    primary = _pick_primary_gpu(cfg.gpus)

    for model in cfg.models:
        mark_stale = False
        orig_slot = model.gpu_pci_slot
        orig_split = list((model.recipe or {}).get("split_gpus") or [])
        if orig_slot in stale_slots or any(s in stale_slots for s in orig_split):
            mark_stale = True
        if orig_slot in slot_remap:
            model.gpu_pci_slot = slot_remap[orig_slot]
        elif orig_slot in gone_slots and primary is not None:
            model.gpu_pci_slot = primary.pci_slot
            mark_stale = True
        if _remap_split_gpus(model, slot_remap, gone_slots) and any(
            s in gone_slots for s in orig_split
        ):
            mark_stale = True
        if mark_stale:
            _mark_tune_stale(model)

    return report
