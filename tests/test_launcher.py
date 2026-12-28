"""Tests for arc_llama.launcher — env construction, command-line building."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from arc_llama.arch import Arch, Backend
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.launcher import LaunchPlan, LlamaServer, build_env, build_plan, vulkan_device_arg
from arc_llama.recipes import KVCacheType


def _gpu(sycl_index: int = 0, backend: Backend = Backend.SYCL) -> GPUConfig:
    return GPUConfig(
        pci_slot="00:00.0",
        sycl_index=sycl_index,
        arch="battlemage",
        backend=backend.value,
    )


class TestBuildEnv:
    def test_sets_device_selector(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        env = build_env(profile, _gpu(sycl_index=2))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2"

    def test_strips_bad_vars(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            os,
            "environ",
            {
                "PATH": "/usr/bin",
                "GGML_SYCL_DISABLE_OPT": "1",
                "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "1",
            },
        )
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        env = build_env(profile, _gpu(sycl_index=0))
        assert "GGML_SYCL_DISABLE_OPT" not in env
        assert "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS" not in env

    def test_applies_arch_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        env = build_env(profile, _gpu(sycl_index=0))
        assert env["SYCL_CACHE_PERSISTENT"] == "0"
        assert env["ZES_ENABLE_SYSMAN"] == "1"

    @pytest.mark.parametrize("windows,inherited,expected", [
        (True, {}, "0"),
        (True, {"GGML_SYCL_BMG_VRAM_CHECK": "1"}, "1"),
        (False, {}, None),
    ])
    def test_bmg_vram_check_off_on_windows_only(
        self, monkeypatch: pytest.MonkeyPatch, windows: bool, inherited: dict[str, str], expected: str | None
    ):
        """b12986 reads 0 MiB free on Windows and refuses every model buffer."""
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin", **inherited})
        monkeypatch.setattr("arc_llama.launcher._IS_WINDOWS", windows)
        monkeypatch.setattr("arc_llama.launcher.oneapi_runtime_env_needed", lambda: False)
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        assert build_env(profile, _gpu()).get("GGML_SYCL_BMG_VRAM_CHECK") == expected
        if not inherited:
            assert "GGML_SYCL_BMG_VRAM_CHECK" not in build_env(profile, _gpu(backend=Backend.VULKAN))

    @pytest.mark.parametrize(
        ("windows", "inherited", "expected"),
        [
            (True, {}, "30"),
            (True, {"GGML_VK_KEEPALIVE": "0"}, "0"),
            (True, {"GGML_VK_KEEPALIVE": "60"}, "60"),
            (False, {}, None),
        ],
    )
    def test_vulkan_keepalive_on_windows_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
        windows: bool,
        inherited: dict[str, str],
        expected: str | None,
    ):
        """Windows Vulkan sets GGML_VK_KEEPALIVE=30 (seconds) unless overridden."""
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin", **inherited})
        monkeypatch.setattr("arc_llama.launcher._IS_WINDOWS", windows)
        monkeypatch.setattr("arc_llama.launcher.oneapi_runtime_env_needed", lambda: False)
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        vk_env = build_env(profile, _gpu(backend=Backend.VULKAN))
        assert vk_env.get("GGML_VK_KEEPALIVE") == expected
        assert "GGML_VK_KEEPALIVE_MS" not in vk_env
        if not inherited:
            sycl_env = build_env(profile, _gpu(backend=Backend.SYCL))
            assert "GGML_VK_KEEPALIVE" not in sycl_env
            assert "GGML_VK_KEEPALIVE_MS" not in sycl_env

    def test_vulkan_keepalive_model_env_override_wins(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.launcher import build_model_env

        monkeypatch.setattr("arc_llama.launcher._IS_WINDOWS", True)
        monkeypatch.setattr("arc_llama.optimized_runtime.model_runtime_defaults", lambda *_a: {})
        gpu = _gpu(backend=Backend.VULKAN)
        model = ModelConfig(
            name="m",
            path="m.gguf",
            gpu_pci_slot=gpu.pci_slot,
            port=18080,
            env={"GGML_VK_KEEPALIVE": "0"},
        )
        cfg = Config(gpus=[gpu], models=[model])
        # After Config: on Windows its folders come from the environment.
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        env = build_model_env(cfg, model, gpu)
        assert env.get("GGML_VK_KEEPALIVE") == "0"
        assert "GGML_VK_KEEPALIVE_MS" not in env

    def test_vulkan_uses_visible_devices(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        gpu = _gpu(sycl_index=2, backend=Backend.VULKAN)
        gpu.vulkan_index = 3
        env = build_env(profile, gpu)
        # Picked with --device (same numbering as --list-devices), not the
        # env var, which indexes the raw Vulkan list in llama.cpp.
        assert vulkan_device_arg([gpu], None) == "Vulkan3"
        assert "GGML_VK_VISIBLE_DEVICES" not in env
        assert "ONEAPI_DEVICE_SELECTOR" not in env

    def test_vulkan_never_falls_back_to_sycl_index(self, monkeypatch: pytest.MonkeyPatch):
        """sycl_index is a Level-Zero index and must never be used as a Vulkan one.

        SYCL enumerates Intel devices only; Vulkan enumerates every vendor. On a
        machine with a discrete NVIDIA card the Arc is Vulkan1 while sycl_index
        is still 0, so passing sycl_index ran models on the NVIDIA GPU. With no
        way to resolve the real index we must leave the variable unset rather
        than guess.
        """
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        env = build_env(profile, _gpu(sycl_index=2, backend=Backend.VULKAN))
        assert "GGML_VK_VISIBLE_DEVICES" not in env
        assert vulkan_device_arg([_gpu(sycl_index=2, backend=Backend.VULKAN)], None) is None

    def test_vulkan_strips_sycl_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            os,
            "environ",
            {
                "PATH": "/usr/bin",
                "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
                "SYCL_CACHE_PERSISTENT": "1",
                "ZES_ENABLE_SYSMAN": "1",
            },
        )
        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)
        env = build_env(profile, _gpu(sycl_index=0, backend=Backend.VULKAN))
        assert "ONEAPI_DEVICE_SELECTOR" not in env
        assert "SYCL_CACHE_PERSISTENT" not in env
        assert "ZES_ENABLE_SYSMAN" not in env

    def test_sycl_sources_setvars_when_runtime_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        if sys.platform == "win32":
            pytest.skip("bash setvars sourcing is not exercised on Windows")
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        setvars = tmp_path / "setvars.sh"
        setvars.write_text("export ONEAPI_ROOT=/fake/oneapi\nexport LD_LIBRARY_PATH=/fake/lib\n")

        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)

        # Force the missing-runtime path and point it at our fake script.
        monkeypatch.setattr("arc_llama.launcher.oneapi_runtime_env_needed", lambda: True)
        monkeypatch.setattr("arc_llama.launcher.oneapi_setvars_path", lambda: setvars)

        env = build_env(profile, _gpu(sycl_index=0))
        assert env["ONEAPI_ROOT"] == "/fake/oneapi"
        assert env["LD_LIBRARY_PATH"] == "/fake/lib"
        # Our device selector must still win.
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0"

    def test_sycl_does_not_source_when_runtime_present(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        setvars = tmp_path / "setvars.sh"
        setvars.write_text("export ONEAPI_ROOT=/should-not-apply\n")

        from arc_llama.arch import profile_for

        profile = profile_for(Arch.BATTLEMAGE)

        monkeypatch.setattr("arc_llama.launcher.oneapi_runtime_env_needed", lambda: False)
        monkeypatch.setattr("arc_llama.launcher.oneapi_setvars_path", lambda: setvars)

        env = build_env(profile, _gpu(sycl_index=0))
        assert "ONEAPI_ROOT" not in env


class TestBuildPlan:
    @pytest.mark.parametrize("ctx,trained,scaling,scale,ceiling", [
        (524288, 262144, None, None, 262144),
        (524288, 262144, "yarn", 2.0, None),
        (1048576, 262144, "yarn", 2.0, 524288),
        (524288, None, None, None, None),
        (262144, 262144, None, None, None),
        (131072, 262144, None, None, None),
        (524288, 262144, None, 2.0, 262144),
    ])
    def test_context_ceiling_warning(
        self, monkeypatch, caplog, ctx, trained, scaling, scale, ceiling
    ):
        monkeypatch.setattr("arc_llama.launcher.trained_context_length", lambda _path: trained)
        monkeypatch.setattr("arc_llama.launcher.build_model_env", lambda *args: {})
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0",
            recipe={"ctx": ctx, "rope_scaling": scaling, "rope_scale": scale})
        with caplog.at_level("WARNING", logger="arc_llama.launcher"):
            plan = build_plan(Config(), model, _gpu())
        warnings = [r.getMessage() for r in caplog.records if "llama.cpp will serve" in r.getMessage()]
        if ceiling is None:
            assert warnings == []
        else:
            assert warnings == [
                f"[m] ctx {ctx} is above the model's trained context {ceiling}; "
                f'llama.cpp will serve {ceiling}. Set rope_scaling = "yarn" and '
                "rope_scale in the recipe to go past it."
            ]
        assert plan.argv[plan.argv.index("-c") + 1] == str(ctx)
        assert model.recipe["ctx"] == ctx
        if scaling:
            assert plan.argv[plan.argv.index("--rope-scaling") + 1] == scaling
            assert plan.argv[plan.argv.index("--rope-scale") + 1] == str(scale)

    @pytest.mark.parametrize("ctx,parallel,warned", [
        (524288, 2, False),
        (1048576, 2, True),
        (524288, 1, True),
    ])
    def test_context_ceiling_warning_checks_each_slot(self, monkeypatch, caplog, ctx, parallel, warned):
        monkeypatch.setattr("arc_llama.launcher.trained_context_length", lambda _path: 262144)
        monkeypatch.setattr("arc_llama.launcher.build_model_env", lambda *args: {})
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0",
            recipe={"ctx": ctx, "parallel": parallel})
        with caplog.at_level("WARNING", logger="arc_llama.launcher"):
            build_plan(Config(), model, _gpu())
        assert ("llama.cpp will serve" in caplog.text) is warned

    def test_includes_model_and_port(self):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        plan = build_plan(cfg, model, gpu)
        assert Path(plan.argv[0]) == Path("/bin/llama-server")
        assert "-m" in plan.argv
        assert "/m.gguf" in plan.argv
        assert "--port" in plan.argv
        assert "18080" in plan.argv
        assert plan.backend_url == "http://127.0.0.1:18080"

    def test_uses_custom_host(self):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        plan = build_plan(cfg, model, gpu, host="0.0.0.0")
        assert plan.backend_url == "http://0.0.0.0:18080"
        assert "--host" in plan.argv
        assert "0.0.0.0" in plan.argv

    def test_env_has_device_selector(self):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=2, arch="battlemage")
        plan = build_plan(cfg, model, gpu)
        assert plan.env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2"

    def test_fake_path_no_mtp_no_ub_injected(self):
        """Non-existent GGUF → no MTP heads → -ub should NOT appear."""
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        plan = build_plan(cfg, model, gpu)
        assert "-ub" not in plan.argv

    def test_sycl_q8_does_not_inject_flash_attn(self):
        # Matches production: q8 V, no --flash-attn, SYCL serves fine.
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="m",
            path="/m.gguf",
            port=18080,
            gpu_pci_slot="00:00.0",
            recipe={
                "cache_type_k": KVCacheType.Q8_0.value,
                "cache_type_v": KVCacheType.Q8_0.value,
            },
        )
        gpu = GPUConfig(
            pci_slot="00:00.0", sycl_index=0, arch="battlemage", backend=Backend.SYCL.value
        )
        plan = build_plan(cfg, model, gpu)
        assert "--flash-attn" not in plan.argv
        assert "-fa" not in plan.argv

    def test_vulkan_q8_auto_injects_flash_attn(self):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="m",
            path="/m.gguf",
            port=18080,
            gpu_pci_slot="00:00.0",
            recipe={
                "cache_type_k": KVCacheType.Q8_0.value,
                "cache_type_v": KVCacheType.Q8_0.value,
            },
        )
        gpu = GPUConfig(
            pci_slot="00:00.0", sycl_index=0, arch="battlemage", backend=Backend.VULKAN.value
        )
        plan = build_plan(cfg, model, gpu)
        assert "--flash-attn" in plan.argv
        # /bin/llama-server is not a real llama-server, so the Vulkan index
        # cannot be resolved and the variable is deliberately left unset
        # rather than guessed from sycl_index.
        assert "GGML_VK_VISIBLE_DEVICES" not in plan.env
        assert "--device" not in plan.argv

    def test_vulkan_q8_with_flash_attn_already_set(self):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="m",
            path="/m.gguf",
            port=18080,
            gpu_pci_slot="00:00.0",
            recipe={
                "cache_type_k": KVCacheType.Q8_0.value,
                "cache_type_v": KVCacheType.Q8_0.value,
                "extra_flags": ["--flash-attn", "on"],
            },
        )
        gpu = GPUConfig(
            pci_slot="00:00.0", sycl_index=0, arch="battlemage", backend=Backend.VULKAN.value
        )
        plan = build_plan(cfg, model, gpu)
        assert plan.argv.count("--flash-attn") == 1


class TestVulkanDevicePick:
    """Vulkan models are pinned with --device VulkanN from --list-devices."""

    @pytest.fixture(autouse=True)
    def _listing(self, monkeypatch: pytest.MonkeyPatch):
        import arc_llama.launcher as launcher_mod

        self.listing: list[tuple[int, str, int | None]] = []
        monkeypatch.setattr(launcher_mod, "list_devices", lambda *_a, **_k: list(self.listing))
        launcher_mod._devices_cached.cache_clear()
        yield
        launcher_mod._devices_cached.cache_clear()

    def _plan(self, name: str = "", vram_mb: int | None = None, extra_flags: list[str] | None = None):
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0",
            recipe={"extra_flags": extra_flags} if extra_flags else None,
        )
        gpu = GPUConfig(
            pci_slot="00:00.0", sycl_index=0, arch="battlemage", backend=Backend.VULKAN.value,
            name=name, vram_mb=vram_mb,
        )
        return build_plan(cfg, model, gpu)

    def test_arc_behind_nvidia(self):
        self.listing = [(0, "NVIDIA GeForce RTX 4060 Ti", 16380), (1, "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 24480)]
        plan = self._plan("Arc Pro B60 Graphics")
        assert plan.argv[plan.argv.index("--device") + 1] == "Vulkan1"
        assert "GGML_VK_VISIBLE_DEVICES" not in plan.env

    def test_unknown_name_picks_intel_by_memory_not_every_gpu(self):
        self.listing = [
            (0, "NVIDIA GeForce RTX 4060 Ti", 16380),
            (1, "Intel(R) Arc(tm) B580 Graphics (BMG G21)", 12216),
            (2, "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 24480),
        ]
        plan = self._plan("Arc Pro B-series", vram_mb=24576)
        assert plan.argv[plan.argv.index("--device") + 1] == "Vulkan2"

    def test_users_own_device_flag_wins(self):
        self.listing = [(0, "NVIDIA GeForce RTX 4060 Ti", 16380), (1, "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 24480)]
        plan = self._plan("Arc Pro B60 Graphics", extra_flags=["--device", "Vulkan0"])
        assert plan.argv.count("--device") == 1
        assert plan.argv[plan.argv.index("--device") + 1] == "Vulkan0"

    def test_empty_listing_passes_no_device(self):
        plan = self._plan("Arc Pro B60 Graphics")
        assert "--device" not in plan.argv


class TestSyclDevicePick:
    """level_zero:N is matched by name, listing each N on its own."""

    @pytest.fixture(autouse=True)
    def _listing(self, monkeypatch: pytest.MonkeyPatch):
        import arc_llama.launcher as launcher_mod

        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})
        monkeypatch.setattr(launcher_mod, "oneapi_runtime_env_needed", lambda: False)
        # Level Zero order; what each level_zero:N selector shows as SYCL0.
        self.level_zero: list[tuple[str, int]] = []
        self.calls: list[str | None] = []

        def fake_list(_binary, backend="Vulkan", env=None, **_k):
            assert backend == "SYCL"
            selector = (env or {}).get("ONEAPI_DEVICE_SELECTOR")
            self.calls.append(selector)
            if selector is None:  # llama.cpp order: default (biggest) device first
                ordered = sorted(self.level_zero, key=lambda d: -d[1])
                return [(i, n, m) for i, (n, m) in enumerate(ordered)]
            n = int(selector.split(":")[1])
            return [(0, *self.level_zero[n])] if n < len(self.level_zero) else []

        monkeypatch.setattr(launcher_mod, "list_devices", fake_list)
        launcher_mod._devices_cached.cache_clear()
        yield
        launcher_mod._devices_cached.cache_clear()

    def _env(self, *gpus: GPUConfig, overrides: dict[str, str] | None = None) -> dict[str, str]:
        from arc_llama.arch import profile_for

        return build_env(
            profile_for(Arch.BATTLEMAGE), gpus[0], llama_server="/bin/llama-server",
            extra_gpus=list(gpus[1:]) or None, overrides=overrides,
        )

    @staticmethod
    def _sycl_gpu(name: str, sycl_index: int) -> GPUConfig:
        return GPUConfig(pci_slot=f"0000:0{sycl_index}:00.0", sycl_index=sycl_index, arch="battlemage", name=name)

    def test_igpu_numbered_first_by_level_zero(self):
        """Windows drops the iGPU from detection, so the Arc's guess is 0."""
        self.level_zero = [("Intel(R) UHD Graphics 770", 23950), ("Intel(R) Arc(TM) B580 Graphics", 12216)]
        env = self._env(self._sycl_gpu("Arc B580 Graphics", 0))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"
        assert self.calls[0] is None  # first listing runs without a selector

    def test_single_device_is_level_zero_0(self):
        """Linux keeps an old iGPU Level Zero can't see, so the Arc's guess is 1."""
        self.level_zero = [("Intel(R) Arc(TM) A770 Graphics", 16225)]
        env = self._env(self._sycl_gpu("Arc A770 Graphics", 1))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0"
        assert self.calls == [None]

    def test_two_arcs_split(self):
        self.level_zero = [("Intel(R) Arc(TM) B580 Graphics", 12216), ("Intel(R) Arc(TM) Pro B60 Graphics", 24480)]
        env = self._env(self._sycl_gpu("Arc Pro B60 Graphics", 0), self._sycl_gpu("Arc B580 Graphics", 1))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1,0"

    def test_unknown_name_keeps_sycl_index(self):
        self.level_zero = [("Intel(R) Arc(TM) B580 Graphics", 12216), ("Intel(R) Arc(TM) Pro B60 Graphics", 24480)]
        env = self._env(self._sycl_gpu("Arc Pro B-series", 1))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"

    def test_empty_listing_keeps_sycl_index(self):
        env = self._env(self._sycl_gpu("Arc Pro B60 Graphics", 2))
        assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2"

    def test_models_own_selector_skips_probe(self):
        self.level_zero = [("Intel(R) Arc(TM) Pro B60 Graphics", 24480)]
        self._env(self._sycl_gpu("Arc Pro B60 Graphics", 1), overrides={"ONEAPI_DEVICE_SELECTOR": "level_zero:3"})
        assert self.calls == []


class TestBuildPlanMtp:
    def test_no_auto_ub_for_mtp(self, metadata_ggufs):
        """MTP detection must not force -ub 8; it regresses prompt-eval throughput."""
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="mtp-qwen",
            path=str(metadata_ggufs["mtp"]),
            port=18080,
            gpu_pci_slot="00:00.0",
        )
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        plan = build_plan(cfg, model, gpu)
        assert "-ub" not in plan.argv

    def test_user_ubatch_size_not_overridden(self, metadata_ggufs):
        """If the recipe already has ubatch_size, don't stomp it."""
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="mtp-qwen",
            path=str(metadata_ggufs["mtp"]),
            port=18080,
            gpu_pci_slot="00:00.0",
            recipe={"ubatch_size": 16},
        )
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        plan = build_plan(cfg, model, gpu)
        idx = plan.argv.index("-ub")
        assert plan.argv[idx + 1] == "16"

    def test_no_auto_ub_for_mtp_on_lunar_lake(self, metadata_ggufs):
        """Xe2 iGPU (Lunar Lake) should also avoid the forced micro-ubatch."""
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="mtp-qwen",
            path=str(metadata_ggufs["mtp"]),
            port=18080,
            gpu_pci_slot="00:00.0",
        )
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="lunar_lake")
        plan = build_plan(cfg, model, gpu)
        assert "-ub" not in plan.argv


class TestLlamaServerLifecycle:
    def test_not_running_before_start(self):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        assert srv.is_running is False

    def test_start_log_dir_creates_parents(self, tmp_path: Path):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        log_dir = tmp_path / "deep" / "logs"
        # We can't actually start a fake binary without mocking Popen,
        # but we can at least assert the log_dir path would be used.
        assert not log_dir.exists()
        # Mock Popen to avoid actually spawning
        import subprocess

        original_popen = subprocess.Popen
        called = {}

        def _fake_popen(*args, **kwargs):
            called["args"] = args
            called["kwargs"] = kwargs

            class FakeProc:
                pid = 12345

                def poll(self):
                    return None

            return FakeProc()

        subprocess.Popen = _fake_popen
        try:
            srv.start(log_dir=log_dir)
            assert log_dir.exists()
            assert srv.is_running is True
        finally:
            subprocess.Popen = original_popen
            # Discard the mock child before closing real log/lock handles.
            srv.process = None
            srv.stop()

    @pytest.mark.asyncio
    async def test_wait_ready_true_when_healthy(self, monkeypatch: pytest.MonkeyPatch):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        # Pretend it's running
        srv.process = type("P", (), {"poll": lambda self: None, "pid": 1})()
        srv.started_at = 0.0

        import httpx

        async def _fake_get(self, url):
            if "/health" in url:
                return type("R", (), {"status_code": 200, "json": lambda self: {"status": "ok"}})()
            return type("R", (), {"status_code": 404})()

        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
        ready = await srv.wait_ready(timeout=2.0)
        assert ready is True

    @pytest.mark.asyncio
    async def test_wait_ready_false_on_crash(self):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        # Simulate crashed process
        srv.process = type("P", (), {"poll": lambda self: 1})()
        ready = await srv.wait_ready(timeout=1.0)
        assert ready is False

    def test_stop_idempotent(self):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        # Should not raise when not running
        srv.stop()
        assert srv.is_running is False

    @pytest.mark.asyncio
    async def test_wait_ready_cancellation_calls_astop(self, monkeypatch):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        srv.process = type("P", (), {"poll": lambda self: None, "pid": 1})()
        srv.started_at = 0.0

        astops = []

        async def _recording_astop(drain_seconds=3.0):
            astops.append(drain_seconds)

        monkeypatch.setattr(srv, "astop", _recording_astop)

        import httpx

        async def _fake_get(self, url):
            return type("R", (), {"status_code": 503})()

        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)

        async def _sleep_then_cancel(delay):
            raise asyncio.CancelledError("mock cancel")

        monkeypatch.setattr(asyncio, "sleep", _sleep_then_cancel)

        with pytest.raises(asyncio.CancelledError):
            await srv.wait_ready(timeout=2.0)
        assert astops == [3.0]

    @pytest.mark.asyncio
    async def test_wait_ready_cancellation_falls_back_to_blocking_stop(self, monkeypatch):
        """If astop() is itself cancelled, the blocking stop() must still run.

        CancelledError is a BaseException, so a naive `except Exception` around
        the async cleanup would let it escape and orphan the subprocess.
        """
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        srv.process = type("P", (), {"poll": lambda self: None, "pid": 1})()
        srv.started_at = 0.0

        async def _cancelled_astop(drain_seconds=3.0):
            raise asyncio.CancelledError("cancelled during cleanup")

        monkeypatch.setattr(srv, "astop", _cancelled_astop)

        stops = []
        monkeypatch.setattr(srv, "stop", lambda *a, **k: stops.append(True))

        import httpx

        async def _fake_get(self, url):
            return type("R", (), {"status_code": 503})()

        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)

        async def _sleep_then_cancel(delay):
            raise asyncio.CancelledError("mock cancel")

        monkeypatch.setattr(asyncio, "sleep", _sleep_then_cancel)

        with pytest.raises(asyncio.CancelledError):
            await srv.wait_ready(timeout=2.0)
        assert stops == [True], "blocking stop() must run when astop() is cancelled"

    @pytest.mark.asyncio
    async def test_astop_offloads_to_thread(self, monkeypatch):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)

        to_thread_calls = []

        async def _fake_to_thread(func, *args, **kwargs):
            to_thread_calls.append((func, args, kwargs))
            return func(*args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _fake_to_thread)

        stop_calls = []

        def _recording_stop(drain_seconds=3.0):
            stop_calls.append(drain_seconds)

        monkeypatch.setattr(srv, "stop", _recording_stop)

        await srv.astop(drain_seconds=1.5)
        assert to_thread_calls
        assert stop_calls == [1.5]


class TestLogHandling:
    def test_log_rotation_renames_existing_large_log(self, tmp_path):
        from arc_llama import launcher as launcher_mod

        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_path = log_dir / "m.log"
        log_path.write_bytes(b"x" * (launcher_mod._MAX_LOG_BYTES + 1))
        launcher_mod._rotate_log(log_path)
        assert not log_path.exists()
        assert (log_dir / "m.log.1").exists()

    def test_tail_log_returns_last_lines(self, tmp_path, monkeypatch):
        from arc_llama.config import Config, GPUConfig, ModelConfig

        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        log_dir = tmp_path / "logs"
        original_popen = subprocess.Popen

        def _fake_popen(*args, **kwargs):
            class FakeProc:
                pid = 12345

                def poll(self):
                    return None

                def send_signal(self, sig):
                    pass

                def wait(self, timeout):
                    self._waited = True

            return FakeProc()

        subprocess.Popen = _fake_popen
        try:
            srv.start(log_dir=log_dir)
            srv._log_file.write(b"line1\nline2\nline3\n")
            srv._log_file.flush()
            assert srv.tail_log(lines=2) == "line2\nline3"
        finally:
            subprocess.Popen = original_popen
        import signal
        from unittest.mock import Mock

        signals = Mock()
        monkeypatch.setattr(os, "killpg", signals, raising=False)
        srv.stop()
        if sys.platform != "win32":
            signals.assert_called_once_with(12345, signal.SIGTERM)

    def test_start_closes_log_file_on_popen_failure(self, monkeypatch, tmp_path):
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        log_dir = tmp_path / "logs"

        closes = []

        class FakeFile:
            def write(self, data):
                pass

            def flush(self):
                pass

            def close(self):
                closes.append(True)

        real_open = open

        def _fake_open(path, mode="r", *args, **kwargs):
            if mode == "ab" and str(path).endswith(".log"):
                return FakeFile()
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _fake_open)

        def _fake_popen(*args, **kwargs):
            raise FileNotFoundError("llama-server not found")

        monkeypatch.setattr(subprocess, "Popen", _fake_popen)

        with pytest.raises(FileNotFoundError):
            srv.start(log_dir=log_dir)
        assert closes
        assert srv._log_path is None


class TestWindowsLifecycle:
    def test_start_uses_hidden_console_without_new_group(self, monkeypatch, tmp_path):
        from arc_llama import launcher as launcher_mod

        monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        log_dir = tmp_path / "logs"
        called = {}
        original_popen = subprocess.Popen

        def _fake_popen(*args, **kwargs):
            called["kwargs"] = kwargs

            class FakeProc:
                pid = 12345

                def poll(self):
                    return None

            return FakeProc()

        subprocess.Popen = _fake_popen
        try:
            srv.start(log_dir=log_dir)
            assert called["kwargs"]["creationflags"] == getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )
            assert "preexec_fn" not in called["kwargs"]
        finally:
            subprocess.Popen = original_popen
            # Discard the mock child before closing real log/lock handles.
            srv.process = None
            srv.stop()

    def test_stop_sends_ctrl_c_then_force_kills_tree_on_timeout(self, monkeypatch):
        from arc_llama import launcher as launcher_mod

        monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        calls = []

        class FakeProc:
            pid = 12345

            def poll(self):
                return None

            def wait(self, timeout):
                if not any(c[0] == "taskkill" for c in calls):
                    raise subprocess.TimeoutExpired("cmd", timeout)

        def _fake_run(cmd, **kwargs):
            calls.append(("taskkill", cmd))
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(subprocess, "run", _fake_run)
        monkeypatch.setattr(launcher_mod, "_send_ctrl_c", lambda pid: calls.append(("ctrl_c", pid)) or True)
        srv.process = FakeProc()
        srv.stop(drain_seconds=0.1)
        assert calls[0] == ("ctrl_c", 12345)
        assert calls[1][0] == "taskkill"
        assert calls[1][1] == ["taskkill", "/F", "/T", "/PID", "12345"]

    def test_stop_skips_force_kill_when_ctrl_c_succeeds(self, monkeypatch):
        from arc_llama import launcher as launcher_mod

        monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
        plan = build_plan(
            Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
            ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
            GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
        )
        srv = LlamaServer(plan)
        calls = []

        class FakeProc:
            pid = 12345

            def poll(self):
                return None

            def wait(self, timeout):
                return None

        def _fake_run(cmd, **kwargs):
            calls.append(("taskkill", cmd))
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(subprocess, "run", _fake_run)
        monkeypatch.setattr(launcher_mod, "_send_ctrl_c", lambda pid: calls.append(("ctrl_c", pid)) or True)
        srv.process = FakeProc()
        srv.stop(drain_seconds=0.1)
        assert calls == [("ctrl_c", 12345)]


def test_build_plan_probe_uses_configured_oneapi_setvars(monkeypatch):
    # The serve-start probe must source the configured setvars, as the launch does, or SYCL b12395+ exits 127.
    from arc_llama.server_caps import ServerCaps

    seen = []
    monkeypatch.setattr(
        "arc_llama.launcher.probe_server_caps", lambda path, **kw: seen.append(kw) or ServerCaps(probed=True)
    )
    cfg = Config()
    cfg.paths.llama_server = "/bin/llama-server"
    cfg.paths.oneapi_setvars = "/opt/oneapi-2026.2/setvars.sh"
    model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
    build_plan(cfg, model, GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"))
    assert seen == [{"env": None, "oneapi_setvars": "/opt/oneapi-2026.2/setvars.sh"}]


class TestBuildPlanFlashAttn:
    def _plan(self, recipe, caps, monkeypatch):
        from arc_llama.server_caps import ServerCaps

        monkeypatch.setattr("arc_llama.launcher.probe_server_caps", lambda path, **_kw: ServerCaps(**caps))
        cfg = Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})())
        model = ModelConfig(
            name="m",
            path="/m.gguf",
            port=18080,
            gpu_pci_slot="00:00.0",
            recipe=recipe,
        )
        gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
        return build_plan(cfg, model, gpu)

    @pytest.mark.parametrize("supported", [True, False])
    def test_reasoning_off_needs_a_binary_with_the_flag(self, monkeypatch, supported):
        plan = self._plan(
            {"extra_flags": ["--reasoning", "off", "--jinja"]},
            {"supports_reasoning_off": supported, "probed": True},
            monkeypatch,
        )
        assert ("--reasoning" in plan.argv) is supported
        assert "--jinja" in plan.argv and ("off" in plan.argv) is supported

    @pytest.mark.parametrize("budget,caps,extra,expected,warning", [
        (256, {}, [], [], "has no --reasoning-budget"),
        (256, {"supports_reasoning_budget": True}, [], ["--reasoning-budget", "-1"], "only accepts reasoning budget -1 or 0"),
        (0, {"supports_reasoning_budget": True}, [], ["--reasoning-budget", "0"], None),
        (-1, {"supports_reasoning_budget": True}, [], ["--reasoning-budget", "-1"], None),
        (256, {"supports_reasoning_budget": True, "supports_positive_reasoning_budget": True}, [], ["--reasoning-budget", "256"], None),
        (256, {}, ["--reasoning-budget", "64"], ["--reasoning-budget", "64"], None),
        (256, {}, ["--reasoning-budget=64"], ["--reasoning-budget=64"], None),
    ])
    def test_reasoning_budget_compatibility_and_manual_override(self, monkeypatch, caplog, budget, caps, extra, expected, warning):
        recipe = {"reasoning_budget": budget, "extra_flags": extra}
        plan = self._plan(recipe, {**caps, "probed": True}, monkeypatch)
        actual = []
        for i, arg in enumerate(plan.argv):
            if arg == "--reasoning-budget":
                actual.extend(plan.argv[i:i + 2])
            elif arg.startswith("--reasoning-budget="):
                actual.append(arg)
        assert actual == expected
        assert recipe == {"reasoning_budget": budget, "extra_flags": extra}
        if warning:
            assert warning in caplog.text

    @pytest.mark.parametrize(
        ("extra", "caps", "expected"),
        [
            ([], {"supports_verbosity": True}, ["-lv", "4"]),
            ([], {"supports_verbosity": False}, []),
            (["-lv", "2"], {"supports_verbosity": True}, ["-lv", "2"]),
            (["--verbose"], {"supports_verbosity": True}, []),
        ],
    )
    def test_trace_verbosity_for_the_startup_device_lines(self, monkeypatch, extra, caps, expected):
        plan = self._plan({"extra_flags": extra}, {**caps, "probed": True}, monkeypatch)
        lv = plan.argv[plan.argv.index("-lv") : plan.argv.index("-lv") + 2] if "-lv" in plan.argv else []
        assert lv == expected
        assert plan.argv.count("-lv") <= 1

    @pytest.mark.parametrize(
        ("extra", "env", "supported", "expected"),
        [
            ([], None, True, ["--cors-origins", "localhost"]),
            ([], None, False, []),  # an older binary would refuse to start
            (["--cors-origins", "https://a.example"], None, True, ["--cors-origins", "https://a.example"]),
            (["--cors-origins=*"], None, True, ["--cors-origins=*"]),
            ([], "https://a.example", True, []),
        ],
    )
    def test_websites_cannot_use_the_engine_port(self, monkeypatch, extra, env, supported, expected):
        monkeypatch.delenv("LLAMA_ARG_CORS_ORIGINS", raising=False)
        if env:
            monkeypatch.setenv("LLAMA_ARG_CORS_ORIGINS", env)
        argv = self._plan({"extra_flags": extra}, {"supports_cors_origins": supported, "probed": True}, monkeypatch).argv
        start = next((i for i, a in enumerate(argv) if a.startswith("--cors-origins")), len(argv))
        assert argv[start : start + len(expected)] == expected
        assert sum(a.startswith("--cors-origins") for a in argv) == bool(expected)

    @pytest.mark.parametrize(
        ("extra", "caps", "cram", "ctxcp"),
        [
            ([], {"supports_cache_ram": True, "supports_ctx_checkpoints": True}, "4000", "8"),
            ([], {}, None, None),  # an older binary without the flags
            (["-cram", "4096", "-ctxcp", "16"], {"supports_cache_ram": True, "supports_ctx_checkpoints": True}, None, None),
            (["--cache-ram=-1"], {"supports_cache_ram": True, "supports_ctx_checkpoints": True}, None, "8"),
        ],
    )
    def test_prompt_cache_ram_is_capped_unless_the_model_sets_it(self, monkeypatch, extra, caps, cram, ctxcp):
        monkeypatch.setattr("arc_llama.issue_report._total_ram_mib", lambda: 16000)  # a quarter of RAM
        argv = self._plan({"extra_flags": extra}, {**caps, "probed": True}, monkeypatch).argv

        def value(flag):
            return argv[argv.index(flag) + 1] if flag in argv else None

        assert value("--cache-ram") == cram
        assert value("--ctx-checkpoints") == ctxcp

    @pytest.mark.parametrize(
        ("key", "flag", "value"),
        [("LLAMA_ARG_CACHE_RAM", "--cache-ram", "0"),
         ("LLAMA_ARG_CTX_CHECKPOINTS", "--ctx-checkpoints", "24")],
    )
    def test_memory_control_environment_wins_over_automatic_flags(self, monkeypatch, key, flag, value):
        monkeypatch.delenv("LLAMA_ARG_CACHE_RAM", raising=False)
        monkeypatch.delenv("LLAMA_ARG_CTX_CHECKPOINTS", raising=False)
        monkeypatch.setenv(key, value)
        monkeypatch.setattr("arc_llama.issue_report._total_ram_mib", lambda: 16000)
        plan = self._plan({}, {
            "supports_cache_ram": True, "supports_ctx_checkpoints": True, "probed": True,
        }, monkeypatch)
        assert plan.env[key] == value
        assert flag not in plan.argv
        other = "--ctx-checkpoints" if flag == "--cache-ram" else "--cache-ram"
        assert other in plan.argv

    def test_prompt_cache_ram_stops_at_llama_cpps_own_default(self, monkeypatch):
        from arc_llama.launcher import default_cache_ram_mib

        monkeypatch.setattr("arc_llama.issue_report._total_ram_mib", lambda: 65536)
        assert default_cache_ram_mib() == 8192

    @pytest.mark.parametrize(("ngram", "expected"), [(True, "draft-mtp,ngram-mod"), (False, "draft-mtp")])
    def test_mtp_ngram_list_keeps_mtp_without_ngram_support(self, monkeypatch, ngram, expected):
        monkeypatch.setattr("arc_llama.launcher.has_mtp_heads", lambda path: True)
        plan = self._plan(
            {"spec_type": "draft-mtp,ngram-mod", "spec_draft_n_max": 3},
            {"supports_speculative": True, "supports_ngram": ngram, "probed": True},
            monkeypatch,
        )
        assert plan.argv[plan.argv.index("--spec-type") + 1] == expected

    @pytest.mark.parametrize("spec_type", ["ngram-mod", "draft-mtp,ngram-mod"])
    def test_unsupported_ngram_and_draft_model_both_fall_back(self, monkeypatch, tmp_path, spec_type):
        draft = tmp_path / "draft.gguf"
        draft.write_bytes(b"test")
        monkeypatch.setattr("arc_llama.launcher.has_mtp_heads", lambda path: True)
        plan = self._plan(
            {"spec_type": spec_type, "spec_draft_model": str(draft), "spec_draft_n_max": 3},
            {"supports_speculative": True, "supports_ngram": False,
             "supports_draft_model": False, "probed": True},
            monkeypatch,
        )
        assert "--spec-type" not in plan.argv
        assert "--spec-draft-model" not in plan.argv
        assert "--spec-draft-n-max" not in plan.argv

    def test_modern_binary_gets_fa_with_value(self, monkeypatch):
        plan = self._plan(
            {"flash_attn": "on"},
            {"supports_flash_attn": True, "flash_attn_takes_value": True, "probed": True},
            monkeypatch,
        )
        idx = plan.argv.index("-fa")
        assert plan.argv[idx + 1] == "on"

    def test_old_binary_gets_bare_fa_for_on(self, monkeypatch):
        plan = self._plan(
            {"flash_attn": "on"},
            {"supports_flash_attn": True, "flash_attn_takes_value": False, "probed": True},
            monkeypatch,
        )
        idx = plan.argv.index("-fa")
        # bare flag: next token (if any) is another option, not a value
        assert idx == len(plan.argv) - 1 or plan.argv[idx + 1].startswith("-")

    def test_old_binary_auto_omitted(self, monkeypatch):
        plan = self._plan(
            {"flash_attn": "auto"},
            {"supports_flash_attn": True, "flash_attn_takes_value": False, "probed": True},
            monkeypatch,
        )
        assert "-fa" not in plan.argv

    def test_unsupported_binary_omits_fa(self, monkeypatch):
        plan = self._plan(
            {"flash_attn": "on"},
            {"supports_flash_attn": False, "flash_attn_takes_value": False, "probed": True},
            monkeypatch,
        )
        assert "-fa" not in plan.argv

    def test_batch_flags_from_recipe(self, monkeypatch):
        plan = self._plan(
            {"ubatch_size": 1024, "batch_size": 2048},
            {"supports_flash_attn": True, "flash_attn_takes_value": True, "probed": True},
            monkeypatch,
        )
        assert plan.argv[plan.argv.index("-ub") + 1] == "1024"
        assert plan.argv[plan.argv.index("-b") + 1] == "2048"


@pytest.mark.parametrize("windows", [False, True])
def test_stop_timeout_retains_child_lock_and_log_until_exit(monkeypatch, tmp_path, windows):
    from unittest.mock import Mock

    from arc_llama import launcher
    from arc_llama.failures import StartupFailureError
    from arc_llama.launcher import LaunchPlan

    monkeypatch.setattr(launcher, "_IS_WINDOWS", windows)
    # This parameter exercises the POSIX process-group path even when the
    # test suite itself runs on Windows, where SIGKILL is not defined.
    monkeypatch.setattr(
        launcher.signal, "SIGKILL", getattr(launcher.signal, "SIGKILL", 9), raising=False
    )
    monkeypatch.setattr(launcher.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(launcher.subprocess, "run", Mock())
    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}), "stuck")
    proc = Mock(pid=12345)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired("fake", 0)
    srv.process = proc
    srv.ready = True
    srv.started_at = 123.0
    srv._log_file = open(tmp_path / "child.log", "wb")
    log_file = srv._log_file
    lock_file = open(tmp_path / "resident.lock", "a+")
    srv._resident_lock = lock_file

    with pytest.raises(StartupFailureError) as caught:
        srv.stop(drain_seconds=0)
    assert caught.value.details["reason"] == "shutdown_timeout"
    assert proc.wait.call_count == 2
    assert srv.process is proc and srv.is_running
    assert srv._resident_lock is lock_file and not lock_file.closed
    assert srv._log_file is log_file and not log_file.closed
    assert srv.started_at == 123.0
    assert not srv.ready

    # Later cleanup reaps the child and then releases resources, idempotently.
    proc.poll.return_value = -9
    srv.stop()
    srv.stop()
    assert srv.process is None and srv._resident_lock is None
    assert lock_file.closed and log_file.closed


def test_windows_taskkill_timeout_keeps_ownership(monkeypatch):
    from unittest.mock import Mock

    from arc_llama import launcher
    from arc_llama.failures import StartupFailureError
    from arc_llama.launcher import LaunchPlan

    monkeypatch.setattr(launcher, "_IS_WINDOWS", True)
    proc = Mock(pid=12345)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired("fake", 0)
    taskkill = Mock(side_effect=subprocess.TimeoutExpired("taskkill", 0))
    monkeypatch.setattr(launcher.subprocess, "run", taskkill)
    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}))
    srv.process = proc
    lock = Mock()
    srv._resident_lock = lock
    with pytest.raises(StartupFailureError) as caught:
        srv.stop(drain_seconds=0)
    assert caught.value.details["reason"] == "shutdown_timeout"
    assert srv.process is proc and srv._resident_lock is lock
    lock.close.assert_not_called()


@pytest.mark.asyncio
async def test_memory_guard_interrupts_a_stalled_health_request(monkeypatch):
    from unittest.mock import Mock

    from arc_llama import launcher
    from arc_llama.failures import StartupFailureError
    from arc_llama.launcher import LaunchPlan

    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}), "target")
    srv.process = Mock(pid=12345)
    srv.process.poll.return_value = None
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def stalled_health(timeout):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    def pressure():
        return {"available_host_mb": 100, "reserved_host_mb": 4096} if entered.is_set() else None

    stops = []

    async def stop(drain_seconds=3.0):
        stops.append(drain_seconds)
        srv.process = None

    monkeypatch.setattr(srv, "_wait_ready_health", stalled_health)
    monkeypatch.setattr(srv, "astop", stop)
    monkeypatch.setattr(launcher, "host_memory_pressure", pressure)
    with pytest.raises(StartupFailureError) as caught:
        await asyncio.wait_for(srv.wait_ready(), timeout=2)
    assert caught.value.category == "out_of_memory"
    assert stops == [0.25]
    assert cancelled.is_set() and not srv.is_running


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_pressure_cleanup_wins_over_health_success(monkeypatch, cancelled):
    from arc_llama import launcher
    from arc_llama.failures import StartupFailureError
    from arc_llama.launcher import LaunchPlan

    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}))
    stopping = asyncio.Event()
    release = asyncio.Event()

    async def health(timeout):
        await stopping.wait()
        srv.ready = True
        return True

    async def stop(drain_seconds=3.0):
        stopping.set()
        await release.wait()

    monkeypatch.setattr(srv, "_wait_ready_health", health)
    monkeypatch.setattr(srv, "astop", stop)
    monkeypatch.setattr(
        launcher,
        "host_memory_pressure",
        lambda: {
            "available_host_mb": 100,
            "reserved_host_mb": 4096,
        },
    )
    waiter = asyncio.create_task(srv.wait_ready())
    await asyncio.wait_for(stopping.wait(), 2)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not waiter.done(), "Readiness cannot return during pressure cleanup"
    if cancelled:
        waiter.cancel()
        await asyncio.sleep(0)
        waiter.cancel()
        await asyncio.sleep(0)
        assert not waiter.done(), "Cancellation cannot detach pressure cleanup"
    release.set()
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, 2)
    else:
        with pytest.raises(StartupFailureError) as caught:
            await asyncio.wait_for(waiter, 2)
        assert caught.value.category == "out_of_memory"
    assert not srv.ready


@pytest.mark.asyncio
async def test_astop_cancellation_waits_for_worker(monkeypatch):
    from arc_llama.launcher import LaunchPlan

    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}))
    entered = asyncio.Event()
    release = asyncio.Event()
    finished = []

    async def worker(func, *args):
        entered.set()
        await release.wait()
        finished.append(True)

    monkeypatch.setattr(asyncio, "to_thread", worker)
    stopper = asyncio.create_task(srv.astop())
    await asyncio.wait_for(entered.wait(), 2)
    stopper.cancel()
    await asyncio.sleep(0)
    stopper.cancel()  # repeated cancellation also must not detach cleanup
    await asyncio.sleep(0)
    assert not stopper.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(stopper, 2)
    assert finished == [True]


def test_concurrent_stops_share_one_cleanup(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    from arc_llama.launcher import LaunchPlan

    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}))
    entered = threading.Event()
    release = threading.Event()
    proc = Mock(pid=12345)
    proc.poll.return_value = None

    def waited(timeout):
        entered.set()
        assert release.wait(2)
        proc.poll.return_value = 0
        return 0

    proc.wait.side_effect = waited
    srv.process = proc
    signals = Mock()
    monkeypatch.setattr(os, "killpg", signals, raising=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(srv.stop)
        assert entered.wait(2)
        second = pool.submit(srv.stop)
        release.set()
        first.result(timeout=2)
        second.result(timeout=2)
    assert proc.wait.call_count == 1
    assert srv.process is None
    if sys.platform != "win32":
        assert signals.call_count == 1


def test_unit_test_signal_barriers():
    # These are fixture sentinels, not native signaling calls. The runner
    # additionally isolates process IDs from the user's desktop.
    for signal_call in (os.kill, os.killpg):
        with pytest.raises(AssertionError, match="signaling is prohibited"):
            signal_call(12345, 15)
    with pytest.raises(AssertionError, match="signaling is prohibited"):
        subprocess.Popen(["taskkill", "/F", "/PID", "12345"])


@pytest.mark.asyncio
async def test_wait_ready_cancelled_before_health_starts(monkeypatch):
    srv = LlamaServer(LaunchPlan(argv=[], env={}, backend_url="", health_url=""))
    started = []
    stopped = []

    async def health(timeout):
        started.append(True)
        return True

    async def cancel_before_yield(*args, **kwargs):
        raise asyncio.CancelledError()

    async def stop(drain_seconds=3.0):
        stopped.append(True)

    monkeypatch.setattr(srv, "_wait_ready_health", health)
    monkeypatch.setattr(srv, "astop", stop)
    monkeypatch.setattr(asyncio, "wait", cancel_before_yield)
    with pytest.raises(asyncio.CancelledError):
        await srv.wait_ready()
    assert started == []
    assert stopped == [True]
    assert srv.ready is False


@pytest.mark.asyncio
async def test_wait_ready_cancelled_during_final_gather(monkeypatch):
    srv = LlamaServer(LaunchPlan(argv=[], env={}, backend_url="", health_url=""))
    draining = asyncio.Event()
    release = asyncio.Event()
    stopped = []

    async def health(timeout):
        srv.ready = True
        return True

    async def memory(pressure_seen):
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await release.wait()

    async def stop(drain_seconds=3.0):
        srv.ready = False
        stopped.append(True)

    monkeypatch.setattr(srv, "_wait_ready_health", health)
    monkeypatch.setattr(srv, "_guard_host_memory", memory)
    monkeypatch.setattr(srv, "astop", stop)
    waiter = asyncio.create_task(srv.wait_ready())
    await asyncio.wait_for(draining.wait(), 1)
    waiter.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert stopped == [True]
    assert srv.ready is False


class TestBuildPlanLoadMode:
    _plan = TestBuildPlanFlashAttn._plan

    def test_modern_binary_gets_load_mode(self, monkeypatch):
        plan = self._plan(
            {"no_mmap": True},
            {"probed": True, "supports_load_mode": True},
            monkeypatch,
        )
        idx = plan.argv.index("--load-mode")
        assert plan.argv[idx + 1] == "none"
        assert "--no-mmap" not in plan.argv

    def test_old_binary_keeps_no_mmap(self, monkeypatch):
        plan = self._plan(
            {"no_mmap": True},
            {"probed": True, "supports_load_mode": False},
            monkeypatch,
        )
        assert "--no-mmap" in plan.argv
        assert "--load-mode" not in plan.argv


def test_cold_load_budget_covers_slow_windows_loads():
    """A 106 s cold load on Windows hit the old 120 s budget and returned 504."""
    import inspect

    from arc_llama import launcher

    assert launcher.DEFAULT_HEALTH_TIMEOUT == 300
    signature = inspect.signature(launcher.LlamaServer.wait_ready)
    assert signature.parameters["timeout"].default == launcher.DEFAULT_HEALTH_TIMEOUT


def _slow_health_server(monkeypatch, ready_after: float):
    """A running server whose /health answers 503 until a fake clock passes ready_after."""
    import types

    import httpx

    from arc_llama import launcher

    clock = {"now": 1000.0}
    start = clock["now"]

    def fake_time() -> float:
        clock["now"] += 5.0
        return clock["now"]

    async def fake_get(self, url):
        ok = clock["now"] - start >= ready_after
        return types.SimpleNamespace(status_code=200 if ok else 503, json=lambda: {"status": "ok"})

    monkeypatch.setattr(launcher, "time", types.SimpleNamespace(time=fake_time))
    monkeypatch.setattr(launcher, "HEALTH_POLL_INTERVAL", 0)
    monkeypatch.setattr(launcher, "host_memory_pressure", lambda: None)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    srv = LlamaServer(LaunchPlan(argv=["unused"], env={}, health_url="http://127.0.0.1:1/health"))
    srv.process = types.SimpleNamespace(poll=lambda: None, pid=1)
    return srv


@pytest.mark.asyncio
async def test_long_first_load_says_it_is_compiling_gpu_kernels_once(monkeypatch, caplog):
    from arc_llama.launcher import FIRST_LOAD_COMPILE_HINT

    srv = _slow_health_server(monkeypatch, ready_after=90.0)
    with caplog.at_level("INFO", logger="arc_llama.launcher"):
        assert await srv._wait_ready_health(timeout=300.0) is True
    hints = [r.getMessage() for r in caplog.records if FIRST_LOAD_COMPILE_HINT in r.getMessage()]
    assert len(hints) == 1
    assert "compiles GPU kernels" in hints[0]
    hints[0].encode("ascii")  # plain text for any Windows console


@pytest.mark.asyncio
async def test_quick_load_skips_the_compile_hint(monkeypatch, caplog):
    from arc_llama.launcher import FIRST_LOAD_COMPILE_HINT

    srv = _slow_health_server(monkeypatch, ready_after=10.0)
    with caplog.at_level("INFO", logger="arc_llama.launcher"):
        assert await srv._wait_ready_health(timeout=300.0) is True
    assert FIRST_LOAD_COMPILE_HINT not in caplog.text


def test_load_timeout_hint_names_the_step_from_this_runs_log():
    from pathlib import Path

    from arc_llama.launcher import FIRST_LOAD_COMPILE_HINT, load_timeout_hint

    logs = Path(__file__).parent / "fixtures" / "startup-logs"
    reading = (logs / "wrong-device-nvidia.txt").read_text()  # load_tensors, no llama_context
    warming = (logs / "vulkan-b60-offloaded.txt").read_text()  # past llama_context
    assert "still reading the model file" in load_timeout_hint(reading)
    assert FIRST_LOAD_COMPILE_HINT in load_timeout_hint(warming)
    assert FIRST_LOAD_COMPILE_HINT in load_timeout_hint("common_init: warming up the model")
    assert "Open the retained model log" in load_timeout_hint("")


def test_run_log_reads_only_this_run(tmp_path):
    from arc_llama.launcher import LlamaServer

    srv = LlamaServer.__new__(LlamaServer)
    log_path = tmp_path / "m.log"
    # Bytes, not text: write_text would turn \n into \r\n on Windows and move the offset.
    log_path.write_bytes(b"llama_context: from an earlier run\nload_tensors: this run\n")
    srv._log_path = log_path
    srv._log_offset = len(b"llama_context: from an earlier run\n")
    assert srv.run_log() == "load_tensors: this run\n"
