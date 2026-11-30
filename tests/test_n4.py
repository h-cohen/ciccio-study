"""N4 regressions: GrabMyo eigh route and the R3 full-pipeline references.

Fast (default) tests exercise the scipy/``evr`` float64 CPU eigensolver route
and the pure routing decision at the GrabMyo sizes that crashed
torch-2.5.1+cu121.  The two full-pipeline reproduction tests are ``slow`` and
therefore excluded by ``-m "not slow"``.
"""

import json
import os
import subprocess

import numpy as np
import pytest
import torch

from src import n4_gpu

MIB = 1024 * 1024
# A 10824 MiB RTX 2080 Ti as reported by nvidia-smi.
FREE_11GIB_CARD = 10824 * MIB
CUDA_TORCH = torch.cuda.is_available()


def _spd_matrix(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)).astype(np.float32)
    k = a @ a.T + np.float32(n) * np.eye(n, dtype=np.float32)
    return (0.5 * (k + k.T)).astype(np.float32)


# --------------------------------------------------------------------------- #
# 1. scipy/evr float64 CPU route (fast)
# --------------------------------------------------------------------------- #
def test_cpu_eigh_scipy_matches_float64_reference():
    n = 96
    k = torch.from_numpy(_spd_matrix(n, seed=3))
    (S, U), tag = n4_gpu._eigh_cpu(k)

    assert tag == n4_gpu.CPU_EIGH_ROUTE == "cpu-scipy"
    assert S.shape == (n,) and U.shape == (n, n)
    # Caller (solve_memory_safe) expects the eigendecomposition in the input
    # dtype (float32); the float64 round-trip is internal only.
    assert S.dtype == torch.float32 and U.dtype == torch.float32
    assert torch.isfinite(S).all() and torch.isfinite(U).all()

    w_ref, _ = np.linalg.eigh(k.numpy().astype(np.float64))
    np.testing.assert_allclose(S.numpy(), w_ref, rtol=1e-4, atol=1e-2)

    U64 = U.double().numpy()
    rec = (U64 * S.double().numpy()[None, :]) @ U64.T
    np.testing.assert_allclose(rec, k.double().numpy(), rtol=1e-4, atol=1e-3)


def test_eigh_dispatch_cpu_tensor_uses_scipy_route():
    n = 64
    k = torch.from_numpy(_spd_matrix(n, seed=4))
    S, U, tag = n4_gpu._eigh(k, n)
    assert tag == n4_gpu.CPU_EIGH_ROUTE
    assert S.dtype == k.dtype and U.dtype == k.dtype
    assert S.shape == (n,) and U.shape == (n, n)


def test_eigh_dispatch_forced_cpu_by_monkeypatched_threshold(monkeypatch):
    monkeypatch.setattr(n4_gpu, "GPU_EIGH_MAX_N", 0)
    n = 48
    k = torch.from_numpy(_spd_matrix(n, seed=5))
    assert n4_gpu.eigh_route(n, "cuda", FREE_11GIB_CARD) == \
        n4_gpu.CPU_EIGH_ROUTE
    S, U, tag = n4_gpu._eigh(k, n)
    assert tag == n4_gpu.CPU_EIGH_ROUTE
    assert S.shape == (n,) and U.shape == (n, n)


@pytest.mark.parametrize("n", [21668, 28888, 40000])
def test_grabmyo_and_primal_sizes_route_to_scipy(n):
    """Pure decision test: no big matrices are allocated."""
    assert n4_gpu.eigh_route(n, "cuda", FREE_11GIB_CARD) == \
        n4_gpu.CPU_EIGH_ROUTE
    assert n4_gpu.eigh_route(n, "cpu") == n4_gpu.CPU_EIGH_ROUTE


def test_small_problem_can_still_use_cusolver():
    assert n4_gpu.eigh_route(4096, "cuda", FREE_11GIB_CARD) == \
        n4_gpu.GPU_EIGH_ROUTE
    assert n4_gpu.eigh_route(n4_gpu.GPU_EIGH_MAX_N, "cuda",
                             FREE_11GIB_CARD) == n4_gpu.GPU_EIGH_ROUTE
    assert n4_gpu.eigh_route(n4_gpu.GPU_EIGH_MAX_N + 1, "cuda",
                             FREE_11GIB_CARD) == n4_gpu.CPU_EIGH_ROUTE


# --------------------------------------------------------------------------- #
# 2. GPU enumeration tolerates the broken global query / dead devices
# --------------------------------------------------------------------------- #
def test_free_gpus_skips_dead_devices(monkeypatch):
    from src import n4_run

    def fake_run(cmd, **_kwargs):
        idx = int(cmd[2])
        if idx in (3, 5):
            raise subprocess.CalledProcessError(255, cmd)

        class _Out:
            stdout = f"GPU-{idx:08d}-dead-beef, 0, 0\n"

        return _Out()

    monkeypatch.setattr(n4_run.subprocess, "run", fake_run)
    got = n4_run.free_gpus_n4(indices=(0, 3, 5, 6))
    assert [i for i, _ in got] == [0, 6]
    assert all(u.startswith("GPU-") for _, u in got)


# --------------------------------------------------------------------------- #
# 3. full-pipeline R3 reproduction (slow)
# --------------------------------------------------------------------------- #
def _isolated_pipeline(monkeypatch, tmp_path):
    """Point the N4 driver at a temp tree; return (n4_run, restore)."""
    from src import n4_run
    from src import x26_run as x26

    monkeypatch.setattr(n4_run, "N4_DIR", tmp_path / "raw_n4")
    monkeypatch.setattr(n4_run, "N4_DRY_DIR", tmp_path / "raw_n4_dry")
    monkeypatch.setattr(n4_run, "JSONL", tmp_path / "results.jsonl")
    saved = (x26.EXP_ID, x26.RESULTS_DIR, x26.DRY_RESULTS_DIR, x26.JSONL)

    def restore():
        x26.EXP_ID, x26.RESULTS_DIR, x26.DRY_RESULTS_DIR, x26.JSONL = saved

    return n4_run, restore


@pytest.mark.slow
def test_slow_grabmyo_o0_s0_r3_reproduces_89_63(monkeypatch, tmp_path):
    from src import x25_heads

    # The x26 reference 89.63 was produced on CPU and the N4 fix's CPU path
    # (scipy fp64) is env-independent; on cuda, run this test under gpu/.venv.
    device = os.environ.get("N4_GRABMYO_SLOW_DEVICE", "cpu")
    if str(device).startswith("cuda") and not CUDA_TORCH:
        pytest.skip("N4_GRABMYO_SLOW_DEVICE=cuda needs the CUDA torch env "
                    "(gpu/.venv); unset it to use the CPU route")
    monkeypatch.setenv("X26_DEVICE", device)
    n4_run, restore = _isolated_pipeline(monkeypatch, tmp_path)
    orig_solve = x25_heads.MemberLiftRidge.solve
    try:
        n4_gpu.install_memory_safe_solve()
        out = n4_run.run_job_n4(
            {"dataset": "grabmyo", "order": 0, "seed": 0,
             "rules": list(n4_run.RULES), "branches": ["G", "R"]},
            verbose=False)
        a_t = float(out["n4"]["final_A_T"])
        assert abs(a_t - 89.63) <= 0.05, f"GrabMyo o0 s0 R3 = {a_t:.4f}"
        stored = json.loads(
            (tmp_path / "raw_n4" / "grabmyo_o0_s0" /
             "metrics.json").read_text())
        assert abs(float(stored["n4"]["final_A_T"]) - a_t) < 1e-12
    finally:
        x25_heads.MemberLiftRidge.solve = orig_solve
        n4_gpu._INSTALLED = False
        restore()


@pytest.mark.slow
@pytest.mark.skipif(
    not CUDA_TORCH,
    reason="WISDM reference 83.13 needs the CUDA torch env (gpu/.venv, "
           "torch 2.5.1+cu121): the CPU fp32 eigensolver selects different "
           "GCV lambdas. Run the slow suite with gpu/.venv/bin/python -m "
           "pytest tests/test_n4.py -m slow -rs")
def test_slow_wisdm_o0_s0_r3_reproduces_83_13(monkeypatch, tmp_path):
    device = os.environ.get("N4_WISDM_SLOW_DEVICE", "cuda:0")
    monkeypatch.setenv("X26_DEVICE", device)
    n4_run, restore = _isolated_pipeline(monkeypatch, tmp_path)
    try:
        out = n4_run.run_job_n4(
            {"dataset": "wisdm", "order": 0, "seed": 0,
             "rules": list(n4_run.RULES), "branches": ["G", "R"]},
            verbose=False)
        a_t = float(out["n4"]["final_A_T"])
        assert abs(a_t - 83.13) <= 0.05, f"WISDM o0 s0 R3 = {a_t:.4f}"
        stored = json.loads(
            (tmp_path / "raw_n4" / "wisdm_o0_s0" /
             "metrics.json").read_text())
        assert abs(float(stored["n4"]["final_A_T"]) - a_t) < 1e-12
    finally:
        restore()
