"""Host / driver checks that matter for Arc inference performance.

Used by ``arc-llama doctor``. Detection is best-effort and never requires
root. Unknown results return None so the UI can say "could not determine".
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("arc_llama.platform_checks")

# PCI resource flag bits (linux/ioport.h)
_IORESOURCE_MEM = 0x00000200

# Without ReBAR, Arc typically exposes a 256 MiB aperture. Treat < 512 MiB as
# "ReBAR off / not usable"; >= 1 GiB as "ReBAR likely on".
_REBAR_OFF_MAX = 512 * 1024 * 1024
_REBAR_ON_MIN = 1024 * 1024 * 1024

# Review threshold, not a claim that every older driver is incompatible.
MIN_WINDOWS_ARC_DRIVER = "32.0.101.8735"


def old_windows_arc_driver_warning(version: str | None) -> str | None:
    if not version or not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", version.strip()):
        return None
    current = tuple(int(part) for part in version.strip().split("."))
    minimum = tuple(int(part) for part in MIN_WINDOWS_ARC_DRIVER.split("."))
    if current < minimum:
        return f"Intel Arc driver {version.strip()} is older than recommended {MIN_WINDOWS_ARC_DRIVER}"
    return None


def _pci_bridge(device: Path) -> bool:
    try:
        return int((device / "class").read_text().strip(), 16) >> 8 == 0x0604
    except (OSError, ValueError):
        return False


def pcie_link_warning(pci_slot: str, sysfs_root: Path = Path("/sys/bus/pci/devices")) -> str | None:
    """Inspect the slot-facing link, resolving sysfs aliases past on-card switches."""
    device = (sysfs_root / pci_slot).resolve()
    parent = device.parent
    # Arc's on-card downstream/upstream ports are Intel bridges. Bound the
    # walk so a chipset switch/uplink can never become the card's slot link.
    for _ in range(2):
        if not (_pci_bridge(parent) and _pci_bridge(parent.parent)):
            break
        try:
            if int((parent / "vendor").read_text().strip(), 16) != 0x8086:
                break
        except (OSError, ValueError):
            break
        device, parent = parent, parent.parent
    try:
        speed = float((device / "current_link_speed").read_text().split()[0])
        width = int((device / "current_link_width").read_text().strip())
        max_speed = float((device / "max_link_speed").read_text().split()[0])
        max_width = int((device / "max_link_width").read_text().strip())
    except (OSError, ValueError, IndexError):
        return None
    if not (0 < speed <= 256 and 0 < max_speed <= 256 and width > 0 and max_width > 0):
        return None
    # Speed alone falls at idle with ASPM; it is not evidence of a bad slot.
    if width >= max_width:
        return None
    generations = {2.5: 1, 5: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7}

    def label(rate: float, lanes: int) -> str:
        generation = generations.get(rate)
        return f"Gen{generation} x{lanes}" if generation else f"{rate:g} GT/s x{lanes}"

    # Name the port that was measured; it differs from the GPU behind on-card switches.
    walked = device != (sysfs_root / pci_slot).resolve()
    port = f"slot port {device.name} (GPU {pci_slot})" if walked else pci_slot
    return f"{port} running at {label(speed, width)}, card supports {label(max_speed, max_width)}"


@dataclass
class CheckResult:
    """One doctor line item."""

    name: str
    ok: bool | None  # True pass, False fail, None unknown/skip
    detail: str
    severity: str = "info"  # info | warn | fail
    hint: str = ""


@dataclass
class DoctorReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.ok is False and c.severity == "fail"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if c.ok is False and c.severity == "warn"]

    def add(
        self,
        name: str,
        ok: bool | None,
        detail: str,
        *,
        severity: str = "info",
        hint: str = "",
    ) -> None:
        if ok is False and severity == "info":
            severity = "warn"
        self.checks.append(
            CheckResult(name=name, ok=ok, detail=detail, severity=severity, hint=hint)
        )


def max_memory_bar_bytes(sysfs_path: str | Path) -> int | None:
    """Largest MMIO BAR size (bytes) for a PCI device via sysfs ``resource``."""
    path = Path(sysfs_path) / "resource"
    if not path.is_file():
        return None
    try:
        text = path.read_text()
    except OSError:
        return None
    largest = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            start = int(parts[0], 16)
            end = int(parts[1], 16)
            flags = int(parts[2], 16)
        except ValueError:
            continue
        if start == 0 and end == 0:
            continue
        if not (flags & _IORESOURCE_MEM):
            continue
        size = end - start + 1
        if size > largest:
            largest = size
    return largest or None


def rebar_likely_enabled(
    sysfs_path: str | Path,
    vram_mb: int | None = None,
) -> bool | None:
    """Heuristic: is Resizable BAR exposing a large VRAM aperture?

    Returns True / False / None (unknown).
    """
    bar = max_memory_bar_bytes(sysfs_path)
    if bar is None:
        return None
    if bar < _REBAR_OFF_MAX:
        return False
    if vram_mb and vram_mb > 0:
        # Half of device VRAM mapped is a strong ReBAR signal.
        if bar >= (vram_mb * 1024 * 1024) // 2:
            return True
    if bar >= _REBAR_ON_MIN:
        return True
    # Between 512 MiB and 1 GiB — ambiguous (some partial BAR configs).
    return None


def format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.1f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.0f} MiB"
    return f"{n} B"


def user_in_groups(*needed: str) -> dict[str, bool]:
    """Return membership for each group name (Linux). Empty on Windows."""
    if sys.platform == "win32":
        return {g: False for g in needed}
    try:
        out = subprocess.run(
            ["id", "-nG"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        groups = set(out.stdout.split())
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        groups = set()
    return {g: g in groups for g in needed}


def level_zero_loader_present() -> tuple[bool, str]:
    """Look for Level Zero loader library on common paths / ldconfig (Linux) or PATH / oneAPI roots (Windows)."""
    if sys.platform == "win32":
        names = (
            "libze_loader.dll",
            "ze_loader.dll",
        )
        search_dirs: list[Path] = []
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        search_dirs.append(Path(program_files_x86) / "Intel" / "oneAPI")
        oneapi_root = os.environ.get("ONEAPI_ROOT") or os.environ.get("CMPLR_ROOT")
        if oneapi_root:
            p = Path(oneapi_root)
            search_dirs.extend([p, p / "lib", p / "bin"])
        # Also check directories on PATH.
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            entry = entry.strip()
            if entry:
                search_dirs.append(Path(entry))

        for d in search_dirs:
            if not d.is_dir():
                continue
            for name in names:
                candidate = d / name
                if candidate.exists():
                    return True, str(candidate)
                try:
                    for child in d.iterdir():
                        if child.is_dir():
                            c2 = child / name
                            if c2.exists():
                                return True, str(c2)
                except OSError:
                    pass
        return False, ""

    names = (
        "libze_loader.so.1",
        "libze_loader.so",
        "libze_intel_gpu.so.1",
        "libze_intel_gpu.so",
    )
    search_dirs = [
        Path("/usr/lib"),
        Path("/usr/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/local/lib"),
        Path("/opt/intel/oneapi/lib"),
        Path("/opt/intel/oneapi/lib/intel64"),
    ]
    # Also walk ONEAPI_ROOT if set.
    oneapi_root = os.environ.get("ONEAPI_ROOT") or os.environ.get("CMPLR_ROOT")
    if oneapi_root:
        search_dirs.append(Path(oneapi_root))
        search_dirs.append(Path(oneapi_root) / "lib")
        search_dirs.append(Path(oneapi_root) / "lib" / "intel64")

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in names:
            # Direct child
            candidate = d / name
            if candidate.exists():
                return True, str(candidate)
            # One level of subdirs (e.g. lib/intel64)
            try:
                for child in d.iterdir():
                    if child.is_dir():
                        c2 = child / name
                        if c2.exists():
                            return True, str(c2)
            except OSError:
                pass

    # ldconfig -p is authoritative when present.
    ldconfig = shutil.which("ldconfig")
    if ldconfig:
        try:
            out = subprocess.run(
                [ldconfig, "-p"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            for name in names:
                if name in out.stdout:
                    m = re.search(rf"{re.escape(name)}[^\n]*=>\s*(\S+)", out.stdout)
                    return True, m.group(1) if m else name
        except (OSError, subprocess.TimeoutExpired):
            pass
    return False, ""


SYCL_RUNTIME_HINT = (
    "This llama.cpp build needs the oneAPI 2026.2 SYCL runtime (builds after b12243). "
    "Install Intel's 2026.2 runtime packages "
    "(see https://github.com/offbyonebit/arc-llama/blob/main/docs/gpu-setup.md), or set "
    "paths.oneapi_setvars to a 2026.2 setvars.sh, and make sure LD_LIBRARY_PATH isn't "
    "loading 2026.1 first. To stay on 2026.1, use --runtime-version b12243."
)


def sycl_runtime_error_hint(output: str) -> str | None:
    """Explain the newer SYCL ABI's loader failure without matching unrelated errors."""
    if "symbol lookup error" not in output or not (
        "defaultAsyncHandler" in output or "libsycl" in output
    ):
        return None
    return SYCL_RUNTIME_HINT


def oneapi_setvars_path() -> Path | None:
    """Return the path to Intel oneAPI's setvars script, if found.

    Searches, in order:
      - ``$ONEAPI_ROOT/setvars.sh`` (or ``.bat`` on Windows)
      - ``$CMPLR_ROOT/../setvars.sh`` (common when only the compiler module is active)
      - ``/opt/intel/oneapi/setvars.sh`` (standard apt install)
      - ``/usr/local/intel/oneapi/setvars.sh`` (common tarball/custom prefix)
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        oneapi_root = os.environ.get("ONEAPI_ROOT")
        if oneapi_root:
            p = Path(oneapi_root) / "setvars.bat"
            if p.exists():
                return p
        cmplr_root = os.environ.get("CMPLR_ROOT")
        if cmplr_root:
            # CMPLR_ROOT points at e.g. ...\oneapi\compiler\2026.1; setvars.bat is two
            # levels above, at the oneapi root.
            p = Path(cmplr_root).parent.parent / "setvars.bat"
            if p.exists():
                return p
        p = base / "Intel" / "oneAPI" / "setvars.bat"
        return p if p.exists() else None

    candidates: list[Path] = []
    oneapi_root = os.environ.get("ONEAPI_ROOT")
    if oneapi_root:
        candidates.append(Path(oneapi_root) / "setvars.sh")
    cmplr_root = os.environ.get("CMPLR_ROOT")
    if cmplr_root:
        # CMPLR_ROOT points at e.g. .../oneapi/compiler/2026.1; setvars.sh is two
        # levels above, at the oneapi root.
        candidates.append(Path(cmplr_root).parent.parent / "setvars.sh")
    candidates.extend(
        [
            Path("/opt/intel/oneapi/setvars.sh"),
            Path("/usr/local/intel/oneapi/setvars.sh"),
        ]
    )
    for p in candidates:
        if p.exists():
            return p
    return None


_ONEAPI_VERSION_RE = re.compile(r"(?:^|[^0-9])(20\d{2})\.(\d+)(?:$|[^0-9])")


def _parse_oneapi_version(text: str) -> tuple[int, int] | None:
    m = _ONEAPI_VERSION_RE.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def oneapi_setvars_version(setvars: Path) -> tuple[int, int] | None:
    """Best-effort (year, minor) version for a oneAPI setvars script, or None if unknown."""
    ver = _parse_oneapi_version(str(setvars))
    if ver is not None:
        return ver
    root = setvars.parent
    latest = root / "compiler" / "latest"
    if latest.exists():
        try:
            ver = _parse_oneapi_version(latest.resolve().name)
            if ver is not None:
                return ver
        except OSError:
            pass
    for base in (root / "compiler", root):
        if not base.is_dir():
            continue
        versions: list[tuple[int, int]] = []
        try:
            for child in base.iterdir():
                if child.is_dir():
                    v = _parse_oneapi_version(child.name)
                    if v is not None:
                        versions.append(v)
        except OSError:
            continue
        if versions:
            return max(versions)
    return None


def oneapi_runtime_env_needed() -> bool:
    """Heuristic: does the current process environment lack oneAPI runtime libs?

    Returns True when neither the Level Zero loader nor the SVML/compiler runtime
    can be found via ldconfig or common oneAPI paths. In that state a SYCL
    llama-server binary is likely to fail at startup with missing-library errors
    or "No device of requested type available".
    """
    if sys.platform == "win32":
        names = (
            "libsvml.dll",
            "libze_loader.dll",
            "ze_loader.dll",
        )
        search_dirs: list[Path] = []
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        search_dirs.append(Path(program_files_x86) / "Intel" / "oneAPI")
        oneapi_root = os.environ.get("ONEAPI_ROOT") or os.environ.get("CMPLR_ROOT")
        if oneapi_root:
            p = Path(oneapi_root)
            search_dirs.extend([p, p / "lib", p / "bin"])
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            entry = entry.strip()
            if entry:
                search_dirs.append(Path(entry))

        for d in search_dirs:
            if not d.is_dir():
                continue
            for name in names:
                if (d / name).exists():
                    return False
                try:
                    for child in d.iterdir():
                        if child.is_dir() and (child / name).exists():
                            return False
                except OSError:
                    pass
        return True

    # The oneAPI compiler runtime (SVML, the SYCL runtime) must be resolvable by the dynamic loader: in the ldconfig
    # cache or on LD_LIBRARY_PATH. Files under /opt/intel or $ONEAPI_ROOT are not enough on their own, and the Level
    # Zero loader does not count: GPU driver packages install it system-wide without the compiler runtime, and a SYCL
    # llama-server then fails with "libsvml.so: cannot open shared object file".
    names = ("libsvml.so", "libsycl.so")
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        d = Path(entry.strip()) if entry.strip() else None
        if d is not None and d.is_dir() and any((d / name).exists() for name in names):
            return False

    ldconfig = shutil.which("ldconfig")
    if ldconfig:
        try:
            out = subprocess.run(
                [ldconfig, "-p"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            for line in out.stdout.splitlines():
                lib = line.strip().split(" ", 1)[0]
                if any(lib == name or lib.startswith(name + ".") for name in names):
                    return False
        except (OSError, subprocess.TimeoutExpired):
            pass

    return True


def source_setvars(setvars_path: Path | str, *, force: bool = False) -> dict[str, str]:
    """Source a oneAPI setvars script and return the resulting environment diff.

    On Linux, runs the script in a bash subprocess and parses null-delimited
    env output. On Windows, runs the equivalent ``setvars.bat`` in ``cmd.exe``
    with ``/U`` and parses UTF-16 ``set`` output. Returns an empty dict if the
    script does not exist or cannot be run. If it exits non-zero, logs a
    warning and still returns any variables it set.
    """
    setvars_path = Path(setvars_path)
    if not setvars_path.exists():
        return {}

    if sys.platform == "win32":
        # setvars.bat must be run from its own directory or it complains.
        # Pass paths via environment variables so the temporary batch file
        # stays pure ASCII, redirect setvars' own output to nul so only `set`
        # writes UTF-16 (`cmd /U`), and strip the helper variables afterwards.
        import tempfile

        wrapper_path: Path | None = None
        run_env = {
            **os.environ,
            "_ARC_LLAMA_SETVARS": str(setvars_path),
            "_ARC_LLAMA_SETVARS_DIR": str(setvars_path.parent),
        }
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".bat", delete=False, encoding="ascii"
            ) as wrapper:
                wrapper_path = Path(wrapper.name)
                wrapper.write("@echo off\n")
                wrapper.write('cd /d "%_ARC_LLAMA_SETVARS_DIR%"\n')
                # `call` is required so cmd resumes the wrapper after the batch.
                wrapper.write(
                    'call "%_ARC_LLAMA_SETVARS%"'
                    + (" --force" if force else "")
                    + " >nul 2>&1\n"
                )
                wrapper.write('set "_ARC_LLAMA_RC=%errorlevel%"\n')
                wrapper.write("set\n")
                wrapper.write("exit /b %_ARC_LLAMA_RC%\n")
            out = subprocess.run(
                ["cmd", "/U", "/C", str(wrapper_path)],
                capture_output=True,
                text=False,
                env=run_env,
                timeout=60,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return {}
        finally:
            if wrapper_path is not None:
                try:
                    os.unlink(wrapper_path)
                except OSError:
                    pass
        if out.returncode != 0:
            log.warning(
                "oneAPI setvars %s exited with code %s; keeping any variables it set",
                setvars_path,
                out.returncode,
            )
        text = out.stdout.decode("utf-16-le", errors="replace").lstrip("\ufeff")
        sourced: dict[str, str] = {}
        for line in text.splitlines():
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.upper() in (
                "_ARC_LLAMA_SETVARS",
                "_ARC_LLAMA_SETVARS_DIR",
                "_ARC_LLAMA_RC",
            ):
                continue
            sourced[key] = value
        return sourced

    # Use bash to source the script and dump the environment. setvars.sh is
    # a bash script, so this is the most reliable way to capture its effects.
    # Avoid `&&`: Intel's script can exit non-zero after already setting what
    # the runtime needs, so capture its exit code while still dumping env.
    script = (
        f"source {shlex.quote(str(setvars_path))}"
        + (" --force" if force else "")
        + " > /dev/null 2>&1; _arc_rc=$?; env -0 | sort -z; exit $_arc_rc"
    )
    try:
        out = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=False,
            timeout=60,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return {}

    if out.returncode != 0:
        log.warning(
            "oneAPI setvars %s exited with code %s; keeping any variables it set",
            setvars_path,
            out.returncode,
        )

    # Parse null-delimited env output.
    sourced = {}
    for item in out.stdout.split(b"\x00"):
        if b"=" not in item:
            continue
        key, _, value = item.partition(b"=")
        key_str = key.decode(errors="replace")
        # Skip bash-only bookkeeping variables.
        if key_str in ("PWD", "SHLVL", "_", "SHELLOPTS", "_arc_rc"):
            continue
        sourced[key_str] = value.decode(errors="replace")

    return sourced


def kernel_module_loaded(name: str) -> bool:
    if sys.platform == "win32":
        return False
    return Path(f"/sys/module/{name}").exists()


# Vulkan on Linux measured about 2x faster with Mesa 26.1+ than with 25.2.8
# (Arc Pro B60, starter model, same box).
MESA_FAST_VULKAN = (26, 1)
_MESA_VERSION_RE = re.compile(r"\bMesa (\d+)\.(\d+)")


def parse_mesa_version(text: str) -> tuple[int, int] | None:
    """Return (major, minor) from vulkaninfo/glxinfo text like ``Mesa 25.2.8``."""
    m = _MESA_VERSION_RE.search(text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def mesa_version() -> tuple[int, int] | None:
    """Best-effort installed Mesa version on Linux; None on Windows or if unknown."""
    if sys.platform == "win32":
        return None
    for cmd in (["vulkaninfo", "--summary"], ["glxinfo", "-B"]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        version = parse_mesa_version(out.stdout)
        if version is not None:
            return version
    return None


def old_mesa_vulkan_warning(version: tuple[int, int] | None) -> str | None:
    """Warning text when Mesa is known and older than 26.1, else None."""
    if version is None or version >= MESA_FAST_VULKAN:
        return None
    return (
        f"Mesa {version[0]}.{version[1]} is older than 26.1. Vulkan on Linux ran about "
        "2x slower on older Mesa in our tests; update Mesa to 26.1 or newer."
    )


MESA_PPA = "ppa:kisak/kisak-mesa"


def _os_release(path: Path = Path("/etc/os-release")) -> dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    pairs = (line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {k.strip(): v.strip().strip('"') for k, v in pairs}


def mesa_upgrade_steps(os_release: dict[str, str] | None = None) -> list[str]:
    """Commands to get Mesa 26.1+ on this distro. Printed only, never run."""
    info = _os_release() if os_release is None else os_release
    ids = {info.get("ID", ""), *info.get("ID_LIKE", "").split()}
    base = info.get("UBUNTU_CODENAME") or (
        info.get("VERSION_CODENAME", "") if info.get("ID") == "ubuntu" else ""
    )
    if "ubuntu" not in ids or not base:
        return ["Update Mesa to 26.1 or newer with your distro's package manager."]
    return [
        "On Ubuntu and Mint, the kisak-mesa PPA has new Mesa. Arc Llama does not run these:",
        f"  sudo add-apt-repository {MESA_PPA}",
        "  sudo apt update",
        "  apt-cache policy mesa-vulkan-drivers   # Candidate should be 26.1 or newer",
        "  sudo apt full-upgrade",
        "Then reboot. To undo it, and before upgrading your Ubuntu or Mint release:",
        "  sudo apt install ppa-purge",
        f"  sudo ppa-purge -d {base} {MESA_PPA}",
    ]


def parse_kernel_version(release: str | None = None) -> tuple[int, int] | None:
    """Return (major, minor) from ``uname -r`` style string."""
    if release is None:
        release = os.uname().release if hasattr(os, "uname") else ""
    m = re.match(r"(\d+)\.(\d+)", release or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))
