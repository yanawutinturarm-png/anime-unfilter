"""Check that this env can really use the RTX 50 (Blackwell, sm_120) GPU.

Run after every dependency change:  uv run python scripts/check_env.py
Exit 0 = OK, 1 = broken (each ERROR line says how to fix it). Warnings never change the exit code.
Standard library only (torch is imported optionally), so it still runs when torch is missing.
"""

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

# RTX 50-series (Blackwell) reports CUDA compute capability 12.0; its kernels are "sm_120".
BLACKWELL = (12, 0)
BLACKWELL_ARCH = "sm_120"
MIN_CUDA = (12, 8)  # first CUDA toolkit that can build sm_120 kernels
MIN_DRIVER = 570  # first NVIDIA driver branch that supports Blackwell
FIX = "fix: owner runs `uv sync --extra gpu` (see docs/decisions.md)"
# Packages that ship their own CUDA kernels: the usual cause of "no kernel image is available"
# even when torch itself is fine (docs/PLAN.md section 10). CLAUDE.md forbids xformers.
RISKY_EXTENSIONS = ("xformers", "flash_attn", "bitsandbytes", "sageattention")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    capability: tuple[int, int]
    driver: str


@dataclass
class Report:
    info: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def render(self) -> str:
        width = max((len(key) for key, _ in self.info), default=0)
        lines = [f"{key:<{width}} : {value}" for key, value in self.info]
        lines += [f"WARNING: {text}" for text in self.warnings]
        lines += [f"ERROR: {text}" for text in self.errors]
        lines.append(f"RESULT: FAIL ({len(self.errors)} error(s))" if self.errors else "RESULT: OK")
        return "\n".join(lines)


def parse_nvidia_smi(text: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader`."""
    gpus = []
    for line in text.strip().splitlines():
        try:
            name, cap, driver = (part.strip() for part in line.split(","))
            major, minor = (int(part) for part in cap.split("."))
        except ValueError:
            continue  # header, warning text, or a driver too old to report compute_cap
        gpus.append(GpuInfo(name, (major, minor), driver))
    return gpus


def query_nvidia_smi() -> list[GpuInfo]:
    """GPUs as the driver sees them, independent of torch. Empty list = no NVIDIA driver."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    cmd = [exe, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(result.stdout)


def find_risky_extensions() -> list[str]:
    # find_spec only locates the package; importing xformers could itself crash or print errors.
    return [name for name in RISKY_EXTENSIONS if importlib.util.find_spec(name) is not None]


def import_torch():
    """Return (torch, None), or (None, reason) when torch is missing or its DLLs fail to load."""
    try:
        import torch
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return torch, None


def cuda_smoke_test(torch) -> str | None:
    """Run one real kernel on the GPU. Returns an error message, or None if it worked."""
    try:
        x = torch.arange(4, device="cuda", dtype=torch.float32)
        total = (x * 2).sum().item()  # (0 + 1 + 2 + 3) * 2 = 12
    except Exception as exc:  # e.g. "CUDA error: no kernel image is available for execution"
        return f"{type(exc).__name__}: {exc}"
    return None if total == 12 else f"wrong result {total} (expected 12)"


def _major_minor(version: str) -> tuple[int, int]:
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


def _check_torch(torch, gpus: list[GpuInfo], report: Report) -> None:
    cuda_build = torch.version.cuda  # None for CPU-only wheels
    available = torch.cuda.is_available()
    report.info += [
        ("torch", torch.__version__),
        ("torch.version.cuda", str(cuda_build)),
        ("cuda available", str(available)),
    ]

    if gpus and cuda_build is None:
        report.errors.append(
            f"torch {torch.__version__} is a CPU-only build but nvidia-smi sees {gpus[0].name}; "
            f"a dependency probably replaced the cu128 wheel. {FIX}"
        )
        return
    if gpus and not available:
        report.errors.append(
            f"torch is built for CUDA {cuda_build} but torch.cuda.is_available() is False "
            "(driver too old, or CUDA_VISIBLE_DEVICES hides the GPU)"
        )
        return
    if not available:
        return  # CPU-only machine (e.g. CI): nothing more to check

    capabilities = []
    for index in range(torch.cuda.device_count()):
        capability = tuple(torch.cuda.get_device_capability(index))
        capabilities.append(capability)
        name = torch.cuda.get_device_name(index)
        report.info.append((f"device {index}", f"{name}, capability {capability}"))
    arch_list = torch.cuda.get_arch_list()
    report.info.append(("arch list", " ".join(arch_list)))

    if BLACKWELL not in capabilities and not any(g.capability == BLACKWELL for g in gpus):
        return
    if _major_minor(cuda_build) < MIN_CUDA:
        report.errors.append(
            f"torch is built for CUDA {cuda_build}; RTX 50 (sm_120) needs CUDA "
            f"{MIN_CUDA[0]}.{MIN_CUDA[1]}+ (the cu128 wheel). {FIX}"
        )
    if BLACKWELL_ARCH not in arch_list:
        report.errors.append(
            f"'{BLACKWELL_ARCH}' is missing from torch.cuda.get_arch_list(), so this torch "
            f"cannot run kernels on an RTX 50 card. {FIX}"
        )
    if not report.errors:
        failure = cuda_smoke_test(torch)
        if failure:
            report.errors.append(
                f"test kernel failed on the GPU: {failure}. torch itself looks right, so the "
                "culprit is usually an extension (xformers, flash-attn, bitsandbytes, "
                "sageattention); see docs/PLAN.md section 10"
            )


def check(torch, torch_error: str | None, gpus: list[GpuInfo], risky: list[str]) -> Report:
    report = Report()
    report.info.append(("python", f"{platform.python_version()} ({sys.executable})"))
    for gpu in gpus:
        cap = f"{gpu.capability[0]}.{gpu.capability[1]}"
        report.info.append(("nvidia-smi", f"{gpu.name}, compute {cap}, driver {gpu.driver}"))
        if gpu.capability == BLACKWELL and int(gpu.driver.split(".")[0]) < MIN_DRIVER:
            report.errors.append(
                f"driver {gpu.driver} is too old for {gpu.name}; install driver {MIN_DRIVER}+"
            )
    if not gpus:
        report.info.append(("nvidia-smi", "no NVIDIA GPU found"))

    if torch is None:
        report.errors.append(f"torch is not importable ({torch_error}). {FIX}")
    else:
        _check_torch(torch, gpus, report)

    for name in risky:
        note = " CLAUDE.md says never install it." if name == "xformers" else ""
        report.warnings.append(
            f"{name} is installed; it ships its own CUDA kernels and often breaks on sm_120.{note}"
        )
    return report


def main() -> int:
    torch, torch_error = import_torch()
    report = check(torch, torch_error, query_nvidia_smi(), find_risky_extensions())
    print(report.render())
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
