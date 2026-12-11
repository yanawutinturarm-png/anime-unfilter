"""scripts/check_env.py with a fake torch and fake nvidia-smi, so it runs on CPU-only machines."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"
RTX_5070 = "NVIDIA GeForce RTX 5070"
CU128_ARCHS = ("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")


@pytest.fixture
def check_env(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_env", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_env", module)
    spec.loader.exec_module(module)
    # Defaults for a clean machine; each test overrides what it needs.
    monkeypatch.setattr(module, "find_risky_extensions", lambda: [])
    monkeypatch.setattr(module, "cuda_smoke_test", lambda torch: None)
    return module


def fake_torch(
    version="2.11.0+cu128",
    cuda="12.8",
    available=True,
    capability=(12, 0),
    arch_list=CU128_ARCHS,
):
    torch = types.ModuleType("torch")
    torch.__version__ = version
    torch.version = types.SimpleNamespace(cuda=cuda)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: 1 if available else 0,
        get_device_name=lambda index=0: RTX_5070,
        get_device_capability=lambda index=0: capability,
        get_arch_list=lambda: list(arch_list) if available else [],
    )
    return torch


def run(check_env, monkeypatch, capsys, torch, gpus):
    monkeypatch.setitem(sys.modules, "torch", torch)  # None makes `import torch` fail
    monkeypatch.setattr(check_env, "query_nvidia_smi", lambda: gpus)
    code = check_env.main()
    return code, capsys.readouterr().out


def blackwell(check_env, driver="616.92"):
    return [check_env.GpuInfo(RTX_5070, (12, 0), driver)]


def test_blackwell_with_sm120_passes(check_env, monkeypatch, capsys):
    code, out = run(check_env, monkeypatch, capsys, fake_torch(), blackwell(check_env))
    assert code == 0
    assert "sm_120" in out
    assert RTX_5070 in out
    assert "RESULT: OK" in out


def test_blackwell_without_sm120_fails(check_env, monkeypatch, capsys):
    torch = fake_torch(arch_list=("sm_80", "sm_90"))
    code, out = run(check_env, monkeypatch, capsys, torch, blackwell(check_env))
    assert code == 1
    assert "sm_120" in out
    assert "RESULT: FAIL" in out


def test_cpu_only_torch_with_nvidia_gpu_fails(check_env, monkeypatch, capsys):
    # The classic "a dependency pulled the PyPI wheel and replaced torch" case.
    torch = fake_torch(version="2.11.0+cpu", cuda=None, available=False)
    code, out = run(check_env, monkeypatch, capsys, torch, blackwell(check_env))
    assert code == 1
    assert "CPU-only" in out
    assert "uv sync --extra gpu" in out


def test_old_cuda_build_on_blackwell_fails(check_env, monkeypatch, capsys):
    torch = fake_torch(version="2.6.0+cu126", cuda="12.6")
    code, out = run(check_env, monkeypatch, capsys, torch, blackwell(check_env))
    assert code == 1
    assert "12.8" in out


def test_missing_torch_fails(check_env, monkeypatch, capsys):
    code, out = run(check_env, monkeypatch, capsys, None, blackwell(check_env))
    assert code == 1
    assert "torch is not importable" in out
    assert "uv sync --extra gpu" in out


def test_old_driver_on_blackwell_fails(check_env, monkeypatch, capsys):
    gpus = blackwell(check_env, driver="566.36")
    code, out = run(check_env, monkeypatch, capsys, fake_torch(), gpus)
    assert code == 1
    assert "570" in out


def test_kernel_launch_failure_fails(check_env, monkeypatch, capsys):
    monkeypatch.setattr(check_env, "cuda_smoke_test", lambda torch: "no kernel image is available")
    code, out = run(check_env, monkeypatch, capsys, fake_torch(), blackwell(check_env))
    assert code == 1
    assert "no kernel image" in out


def test_xformers_warns_but_does_not_fail(check_env, monkeypatch, capsys):
    monkeypatch.setattr(check_env, "find_risky_extensions", lambda: ["xformers"])
    code, out = run(check_env, monkeypatch, capsys, fake_torch(), blackwell(check_env))
    assert code == 0
    assert "WARNING" in out
    assert "xformers" in out


def test_no_gpu_cpu_torch_passes(check_env, monkeypatch, capsys):
    # CPU-only CI box: nothing to check against, so OK.
    torch = fake_torch(version="2.11.0+cpu", cuda=None, available=False)
    code, out = run(check_env, monkeypatch, capsys, torch, [])
    assert code == 0
    assert "RESULT: OK" in out


def test_parse_nvidia_smi(check_env):
    text = "NVIDIA GeForce RTX 5070, 12.0, 616.92\ngarbage line\n"
    assert check_env.parse_nvidia_smi(text) == [
        check_env.GpuInfo("NVIDIA GeForce RTX 5070", (12, 0), "616.92")
    ]


@pytest.mark.gpu
def test_real_environment_passes():
    """The real machine: owner's cu128 torch on the RTX 50 card."""
    spec = importlib.util.spec_from_file_location("check_env_real", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_env_real"] = module
    spec.loader.exec_module(module)
    assert module.main() == 0
