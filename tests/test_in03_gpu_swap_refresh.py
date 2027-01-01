"""Tests for IN03 GPU swap detection and `arc-llama gpus --refresh`."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from arc_llama.arch import Arch, Backend
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, init_config_from_detection, load_config
from arc_llama.detect import DetectedGPU
from arc_llama.gpu_refresh import detect_gpu_changes, normalize_gpu_name, refresh_config_gpus


def _gpu(
    slot: str,
    device_id: int,
    arch: Arch,
    name: str,
    vram_mb: int,
    index: int = 0,
) -> DetectedGPU:
    det = DetectedGPU(
        pci_slot=slot,
        device_id=device_id,
        arch=arch,
        name=name,
        driver="xe",
        vram_mb=vram_mb,
        drm_card=f"card{index}",
        drm_render=f"renderD{128 + index}",
        sysfs_path=f"/sys/bus/pci/devices/{slot}",
    )
    det._index = index  # type: ignore[attr-defined]
    return det


def _tuned_model(name: str, slot: str) -> ModelConfig:
    return ModelConfig(
        name=name,
        path=f"/models/{name}.gguf",
        port=18080,
        gpu_pci_slot=slot,
        display_name=f"Display {name}",
        kv_class="gemma_swa",
        aliases=[f"{name}-alias"],
        recipe={"ctx": 32768, "n_gpu_layers": 99, "flash_attn": "on", "extra_flags": ["--foo"]},
        tune_state="tuned",
        tune_fingerprint="fp-old",
        tuned_at=1234.0,
        tune_error="old",
    )


def test_normalize_gpu_name_strips_windows_vram_annotation() -> None:
    assert normalize_gpu_name("Intel Arc Pro B60 (VRAM from device-ID table)") == normalize_gpu_name(
        "Intel  Arc Pro B60"
    )
    assert normalize_gpu_name("Intel Arc B580 (VRAM 12 GiB)") == "intel arc b580"


def test_init_config_saves_device_id() -> None:
    cfg = init_config_from_detection([_gpu("0000:03:00.0", 0xE211, Arch.BATTLEMAGE, "Arc Pro B60", 24576)])
    assert cfg.gpus[0].device_id == 0xE211


def test_same_slot_swapped_card_preserves_model_settings_and_marks_tune_stale() -> None:
    a770 = GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch=Arch.ALCHEMIST.value,
        vram_mb=16384,
        enabled=True,
        name="Intel Arc A770",
        backend=Backend.VULKAN.value,
        vulkan_index=1,
        device_id=0x56A0,
    )
    model = _tuned_model("qwen", "0000:03:00.0")
    cfg = Config(gpus=[a770], models=[model])
    b580 = _gpu("0000:03:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288, index=0)

    report = refresh_config_gpus(cfg, [b580])
    assert len(report.swapped) == 1
    assert report.has_warnings
    assert cfg.gpus[0].name == "Intel Arc B580"
    assert cfg.gpus[0].arch == Arch.BATTLEMAGE.value
    assert cfg.gpus[0].vram_mb == 12288
    assert cfg.gpus[0].device_id == 0xE20B
    assert cfg.gpus[0].backend == Backend.VULKAN.value
    assert cfg.gpus[0].enabled is True
    assert cfg.gpus[0].vulkan_index is None

    assert model.gpu_pci_slot == "0000:03:00.0"
    assert model.recipe == {"ctx": 32768, "n_gpu_layers": 99, "flash_attn": "on", "extra_flags": ["--foo"]}
    assert model.display_name == "Display qwen"
    assert model.kv_class == "gemma_swa"
    assert model.aliases == ["qwen-alias"]
    assert model.tune_state == "untuned"
    assert model.tune_fingerprint == ""
    assert model.tuned_at is None
    assert model.tune_error == ""


def test_legacy_config_without_device_id_matches_windows_name_suffix_and_case_insensitive_slot() -> None:
    legacy = GPUConfig(
        pci_slot="0000:0A:00.0",
        sycl_index=2,
        arch=Arch.BATTLEMAGE.value,
        vram_mb=24576,
        enabled=True,
        name="Intel Arc Pro B60 (VRAM from device-ID table)",
        backend=Backend.SYCL.value,
        vulkan_index=2,
        device_id=None,
    )
    det = _gpu("0000:0a:00.0", 0xE211, Arch.BATTLEMAGE, "Intel Arc Pro B60", 24576, index=0)
    report = detect_gpu_changes([legacy], [det])
    assert not report.has_changes

    cfg = Config(gpus=[legacy], models=[_tuned_model("m", "0000:0A:00.0")])
    refresh_report = refresh_config_gpus(cfg, [det])
    assert refresh_report.backfilled_device_ids is True
    assert cfg.gpus[0].device_id == 0xE211
    assert cfg.gpus[0].vulkan_index == 2
    assert cfg.gpus[0].sycl_index == 2  # preserves pinned index on unchanged slot
    assert cfg.models[0].tune_state == "tuned"


def test_moved_card_new_slot_updates_model_slot_preserves_settings_and_marks_tune_stale() -> None:
    old = GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch=Arch.BATTLEMAGE.value,
        vram_mb=24576,
        enabled=True,
        name="Intel Arc Pro B60",
        backend=Backend.SYCL.value,
        vulkan_index=1,
        device_id=0xE211,
    )
    model = _tuned_model("b60-model", "0000:03:00.0")
    model.recipe["split_gpus"] = ["0000:03:00.0", "0000:03:00.0"]
    cfg = Config(gpus=[old], models=[model])
    moved = _gpu("0000:07:00.0", 0xE211, Arch.BATTLEMAGE, "Intel Arc Pro B60", 24576, index=0)

    report = refresh_config_gpus(cfg, [moved])
    assert len(report.moved) == 1
    assert report.has_warnings
    assert cfg.gpus[0].pci_slot == "0000:07:00.0"
    assert cfg.gpus[0].vulkan_index is None
    assert model.gpu_pci_slot == "0000:07:00.0"
    assert model.recipe["split_gpus"] == ["0000:07:00.0"]
    assert model.recipe["ctx"] == 32768
    assert model.recipe["extra_flags"] == ["--foo"]
    assert model.tune_state == "untuned"


def test_split_gpus_collapses_cleanly_when_partner_gone_and_handles_non_list() -> None:
    g1 = GPUConfig("0000:03:00.0", 0, Arch.BATTLEMAGE.value, 24576, True, "Intel Arc Pro B60", device_id=0xE211)
    g2 = GPUConfig("0000:08:00.0", 1, Arch.BATTLEMAGE.value, 12288, True, "Intel Arc B580", device_id=0xE20B)
    split_model = _tuned_model("split", "0000:03:00.0")
    split_model.recipe["split_gpus"] = ["0000:03:00.0", "0000:08:00.0"]
    split_model.recipe["tensor_split"] = [2.0, 1.0]
    split_model.recipe["split_mode"] = "layer"
    weird_model = _tuned_model("weird", "0000:03:00.0")
    weird_model.recipe["split_gpus"] = "not-a-list"
    cfg = Config(gpus=[g1, g2], models=[split_model, weird_model])

    det1 = _gpu("0000:03:00.0", 0xE211, Arch.BATTLEMAGE, "Intel Arc Pro B60", 24576, index=0)
    report = refresh_config_gpus(cfg, [det1])
    assert report.split_cleared == ["split"]
    assert "split_gpus" not in split_model.recipe
    assert "tensor_split" not in split_model.recipe
    assert "split_mode" not in split_model.recipe
    assert split_model.tune_state == "untuned"
    assert weird_model.recipe["ctx"] == 32768

    # 3-GPU split losing one card clears mismatched tensor_split as well.
    g3 = GPUConfig("0000:09:00.0", 2, Arch.ALCHEMIST.value, 16384, True, "Intel Arc A770", device_id=0x56A0)
    tri = _tuned_model("tri", "0000:03:00.0")
    tri.recipe["split_gpus"] = ["0000:03:00.0", "0000:08:00.0", "0000:09:00.0"]
    tri.recipe["tensor_split"] = [2.0, 1.0, 1.0]
    tri.recipe["split_mode"] = "layer"
    tri_cfg = Config(gpus=[g1, g2, g3], models=[tri])
    det2 = _gpu("0000:08:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288, index=1)
    tri_report = refresh_config_gpus(tri_cfg, [det1, det2])
    assert tri_report.split_cleared == ["tri"]
    assert "split_gpus" not in tri.recipe
    assert "tensor_split" not in tri.recipe
    assert "split_mode" not in tri.recipe
    assert tri.tune_state == "untuned"

    # Corrupt non-string split_gpus entry on unchanged hardware sets has_changes=True.
    bad = _tuned_model("bad-split", "0000:03:00.0")
    bad.recipe["split_gpus"] = [123]
    bad_cfg = Config(gpus=[g1], models=[bad])
    bad_report = refresh_config_gpus(bad_cfg, [det1])
    assert bad_report.split_cleared == ["bad-split"]
    assert bad_report.has_changes is True
    assert "split_gpus" not in bad.recipe


def test_added_card_appended_disabled_and_all_disabled_stays_disabled_without_reassign() -> None:
    existing = GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch=Arch.BATTLEMAGE.value,
        vram_mb=24576,
        enabled=False,
        name="Intel Arc Pro B60",
        device_id=0xE211,
    )
    model = _tuned_model("m1", "0000:03:00.0")
    cfg = Config(gpus=[existing], models=[model])
    det1 = _gpu("0000:03:00.0", 0xE211, Arch.BATTLEMAGE, "Intel Arc Pro B60", 24576, index=0)
    det2 = _gpu("0000:08:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288, index=1)

    report = refresh_config_gpus(cfg, [det1, det2])
    assert len(report.added) == 1
    assert not report.has_warnings
    assert [g.pci_slot for g in cfg.gpus] == ["0000:03:00.0", "0000:08:00.0"]
    assert cfg.gpus[0].enabled is False
    assert cfg.gpus[1].enabled is False
    assert cfg.gpus[1].device_id == 0xE20B
    assert model.gpu_pci_slot == "0000:03:00.0"
    assert model.tune_state == "tuned"


def test_two_cards_swapping_slots_and_string_device_id() -> None:
    a = GPUConfig("0000:03:00.0", 0, Arch.ALCHEMIST.value, 16384, True, "Intel Arc A770", device_id="0x56A0")  # type: ignore[arg-type]
    b = GPUConfig("0000:08:00.0", 1, Arch.BATTLEMAGE.value, 12288, True, "Intel Arc B580", device_id=0xE20B)
    cfg = Config(gpus=[a, b], models=[_tuned_model("m1", "0000:03:00.0"), _tuned_model("m2", "0000:08:00.0")])
    det_b = _gpu("0000:03:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288, index=0)
    det_a = _gpu("0000:08:00.0", 0x56A0, Arch.ALCHEMIST, "Intel Arc A770", 16384, index=1)

    report = refresh_config_gpus(cfg, [det_b, det_a])
    assert len(report.swapped) == 2
    assert cfg.gpus[0].device_id == 0xE20B
    assert cfg.gpus[1].device_id == 0x56A0
    assert all(m.tune_state == "untuned" for m in cfg.models)


def test_gone_card_reassigns_models_to_new_primary_gpu() -> None:
    old = GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch=Arch.ALCHEMIST.value,
        vram_mb=16384,
        enabled=True,
        name="Intel Arc A770",
        device_id=0x56A0,
    )
    model = _tuned_model("m1", "0000:03:00.0")
    cfg = Config(gpus=[old], models=[model])
    new = _gpu("0000:09:00.0", 0xE211, Arch.BATTLEMAGE, "Intel Arc Pro B60", 24576, index=0)

    report = refresh_config_gpus(cfg, [new])
    assert len(report.gone) == 1
    assert len(report.added) == 1
    assert [g.pci_slot for g in cfg.gpus] == ["0000:09:00.0"]
    assert cfg.gpus[0].enabled is True
    assert model.gpu_pci_slot == "0000:09:00.0"
    assert model.recipe["ctx"] == 32768
    assert model.tune_state == "untuned"


def test_empty_detection_leaves_config_untouched() -> None:
    existing = GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch=Arch.BATTLEMAGE.value,
        vram_mb=24576,
        enabled=True,
        name="Intel Arc Pro B60",
        device_id=0xE211,
    )
    model = _tuned_model("m1", "0000:03:00.0")
    cfg = Config(gpus=[existing], models=[model])

    report = refresh_config_gpus(cfg, [])
    assert not report.has_changes
    assert len(cfg.gpus) == 1
    assert cfg.gpus[0].pci_slot == "0000:03:00.0"
    assert model.tune_state == "tuned"


def test_gpus_refresh_cli_and_empty_detection_exit_2(tmp_path: Path, monkeypatch) -> None:
    import arc_llama.cli as cli_mod

    config_path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch=Arch.ALCHEMIST.value,
                vram_mb=16384,
                enabled=True,
                name="Intel Arc A770",
                device_id=0x56A0,
            )
        ],
        models=[_tuned_model("chat-a", "0000:03:00.0")],
    )
    cfg.save(config_path)
    runner = CliRunner()

    # Empty detection exits 2 without changing config.
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    empty_res = runner.invoke(cli, ["--config", str(config_path), "gpus", "--refresh"])
    assert empty_res.exit_code == 2
    assert load_config(config_path).gpus[0].name == "Intel Arc A770"

    # Real swap updates config and preserves model settings.
    b580 = _gpu("0000:03:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [b580])
    res = runner.invoke(cli, ["--config", str(config_path), "gpus", "--refresh"])
    assert res.exit_code == 0, res.output
    assert "Intel Arc B580" in res.output
    reloaded = load_config(config_path)
    assert reloaded.gpus[0].device_id == 0xE20B
    assert reloaded.gpus[0].vram_mb == 12288
    assert reloaded.models[0].recipe["ctx"] == 32768
    assert reloaded.models[0].tune_state == "untuned"


def test_warn_gpu_changes_uses_enrich_false(monkeypatch, capsys) -> None:
    import arc_llama.cli as cli_mod

    calls: list[dict[str, object]] = []

    def fake_detect(**kwargs):
        calls.append(kwargs)
        return [_gpu("0000:03:00.0", 0xE20B, Arch.BATTLEMAGE, "Intel Arc B580", 12288)]

    monkeypatch.setattr(cli_mod, "detect_gpus", fake_detect)
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch=Arch.ALCHEMIST.value,
                vram_mb=16384,
                enabled=True,
                name="Intel Arc A770",
                device_id=0x56A0,
            )
        ]
    )
    cli_mod._warn_gpu_changes(cfg)
    assert calls == [{"enrich": False}]
    out = capsys.readouterr().out
    assert "arc-llama gpus --refresh" in out
