"""Per-engine capability flags and user-facing explanations.

Single source of truth for whether a configured model supports llama.cpp-only
tuning, benchmarking sweeps, speculative decoding, recipe sharing, context
estimation, and launch-settings controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BLINE_NO_TUNING = "B-Line sets itself up, so there's nothing to tune."
BLINE_SETTINGS_REASON = (
    "B-Line sets itself up. Only its preset, idle time, and environment can be changed here."
)
BLINE_SETTINGS_HINT = "Change context, KV cache, or engine flags in B-Line's own settings."


@dataclass(frozen=True)
class EngineCapabilities:
    """What an engine lets Arc Llama tune, probe, share, or edit."""

    engine: str
    label: str
    supports_tuning: bool
    supports_benchmark_sweep: bool
    supports_speculative: bool
    supports_mtp_tuning: bool
    supports_recipe_share: bool
    supports_llama_settings: bool
    supports_context_estimate: bool
    editable_fields: tuple[str, ...]
    no_tuning_reason: str = ""
    settings_reason: str = ""
    settings_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "label": self.label,
            "supports_tuning": self.supports_tuning,
            "supports_benchmark_sweep": self.supports_benchmark_sweep,
            "supports_speculative": self.supports_speculative,
            "supports_mtp_tuning": self.supports_mtp_tuning,
            "supports_recipe_share": self.supports_recipe_share,
            "supports_llama_settings": self.supports_llama_settings,
            "supports_context_estimate": self.supports_context_estimate,
            "editable_fields": list(self.editable_fields),
            "no_tuning_reason": self.no_tuning_reason,
            "settings_reason": self.settings_reason,
            "settings_hint": self.settings_hint,
        }


_LLAMA_CPP_CAPS = EngineCapabilities(
    engine="llama_cpp",
    label="llama.cpp",
    supports_tuning=True,
    supports_benchmark_sweep=True,
    supports_speculative=True,
    supports_mtp_tuning=True,
    supports_recipe_share=True,
    supports_llama_settings=True,
    supports_context_estimate=True,
    editable_fields=(),
)

_BLINE_CAPS = EngineCapabilities(
    engine="bline",
    label="B-Line",
    supports_tuning=False,
    supports_benchmark_sweep=False,
    supports_speculative=False,
    supports_mtp_tuning=False,
    supports_recipe_share=False,
    supports_llama_settings=False,
    supports_context_estimate=False,
    editable_fields=("env", "idle_unload_minutes", "bline_preset"),
    no_tuning_reason=BLINE_NO_TUNING,
    settings_reason=BLINE_SETTINGS_REASON,
    settings_hint=BLINE_SETTINGS_HINT,
)


def engine_capabilities(model_or_engine: Any) -> EngineCapabilities:
    """Return capabilities for a model object or engine name string."""
    if isinstance(model_or_engine, str):
        raw = model_or_engine
    else:
        raw = getattr(model_or_engine, "engine", "") or ""
    engine = raw.strip() or "llama_cpp"
    if engine == "llama_cpp":
        return _LLAMA_CPP_CAPS
    if engine == "bline":
        return _BLINE_CAPS
    return EngineCapabilities(
        engine=engine,
        label=engine,
        supports_tuning=False,
        supports_benchmark_sweep=False,
        supports_speculative=False,
        supports_mtp_tuning=False,
        supports_recipe_share=False,
        supports_llama_settings=False,
        supports_context_estimate=False,
        editable_fields=("env", "idle_unload_minutes"),
        no_tuning_reason=f"{engine} manages its own setup, so there's nothing to tune.",
        settings_reason=(
            f"{engine} manages its own launch settings. "
            "Only idle time and environment can be changed here."
        ),
        settings_hint=f"Change other launch options in {engine}'s own settings.",
    )
