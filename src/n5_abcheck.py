"""N5-AB equivalence check: branch-G arm AB of ``src/n5_run.py`` vs N7.

For the named runs (default: HAR o0s0 and UWave o0s0) this calls the exact
branch-G entry point of ``src/n5_run.py`` (``run_branch_g`` -> ``AB``, i.e.
MiniRocket on the C input-normalised channels ``[x]`` only, K = 32, PCA-64,
no whitening fit) and compares the per-step score matrices with the stored N7
arm-AB runs (``results/raw_n7/AB/<run>/scores_G.npz``).  Scores are re-written
to ``results/raw_n5_abcheck/<run>/`` together with the diffs.

    uv run python -m src.n5_abcheck
    uv run python -m src.n5_abcheck --runs har_o0_s0,uwave_o0_s0

Pass criterion (task N5-AB): max relative score difference <= 1e-4 per step.
A full ``src/n5_run.py --g-input AB --m 10000`` run is not needed (branch R
is unchanged by the input arm).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
N7_AB = REPO_ROOT / "results" / "raw_n7" / "AB"
OUT_DIR = REPO_ROOT / "results" / "raw_n5_abcheck"
N_KERNELS = 10_000
P_PCA = 64
TOL = 1e-4
THREADS = int(os.environ.get("N5_THREADS", "5"))


def _parse_run(name: str) -> tuple[str, int, int]:
    dataset, sep, rest = str(name).partition("_o")
    assert sep and "_s" in rest, f"bad run id {name!r}"
    order, seed = rest.split("_s")
    return dataset, int(order), int(seed)


def check_run(name: str, out_dir: Path, device: str = "cpu",
              tol: float = TOL, verbose: bool = True) -> dict:
    """One run: n5 branch G (AB) vs the stored N7 arm-AB scores."""
    import torch

    from src import n5_run

    torch.set_num_threads(int(THREADS))
    dataset, order, seed = _parse_run(name)
    ref_path = N7_AB / name / "scores_G.npz"
    assert ref_path.is_file(), f"missing N7 reference {ref_path}"
    t0 = time.perf_counter()
    bg = n5_run.run_branch_g(dataset, order, seed, g_input="AB", device=device,
                             n_kernels=N_KERNELS, p=P_PCA, verbose=verbose)
    G = [np.asarray(S, dtype=np.float64) for S in bg["scores"]]

    ref_z = np.load(ref_path)
    keys = sorted((k for k in ref_z.files if k.startswith("G_t")),
                  key=lambda k: int(k[3:]))
    ref = [np.asarray(ref_z[k], dtype=np.float64) for k in keys]
    assert len(G) == len(ref), (len(G), len(ref))
    steps = []
    for t, (g, r) in enumerate(zip(G, ref)):
        assert g.shape == r.shape, (t, g.shape, r.shape)
        max_abs = float(np.abs(g - r).max())
        scale = max(float(np.abs(r).max()), 1e-12)
        steps.append({"t": t, "shape": list(g.shape), "max_abs": max_abs,
                      "rel": max_abs / scale})
    worst = max(s["rel"] for s in steps)
    rec = {
        "run_id": name, "check": "branch_G_AB_vs_n7", "exp_id": "n5_abcheck",
        "dataset": dataset, "order": int(order), "seed": int(seed),
        "status": "ok", "g_input": str(bg["g_input"]),
        "n_ch": int(bg["n_ch"]), "d_raw": int(bg["d_raw"]),
        "K_mean": float(bg["K_mean"]), "n_kernels": int(N_KERNELS),
        "p": int(P_PCA), "device": str(device), "threads": int(THREADS),
        "tolerance_rel": float(tol), "max_rel": float(worst),
        "steps": steps, "pass": bool(worst <= tol),
        "seconds": float(time.perf_counter() - t0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reference": str(ref_path.relative_to(REPO_ROOT)),
    }
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "scores_G.npz",
                        **{f"G_t{t}": np.asarray(S, np.float32)
                           for t, S in enumerate(G)})
    (d / "metrics.json.tmp").write_text(json.dumps(rec, indent=2) + "\n")
    (d / "metrics.json.tmp").replace(d / "metrics.json")
    print(f"[n5-abcheck] {name}: n_ch={rec['n_ch']} d_raw={rec['d_raw']} "
          f"max_rel={worst:.3e} {'PASS' if rec['pass'] else 'FAIL'} "
          f"({rec['seconds']:.0f}s)", flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="N5-AB: branch-G vs N7 arm AB")
    ap.add_argument("--runs", default="har_o0_s0,uwave_o0_s0")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    names = [s.strip() for s in str(a.runs).split(",") if s.strip()]
    assert names, "--runs is empty"
    out = Path(a.out_dir)
    recs, failed = [], []
    for name in names:
        try:
            rec = check_run(name, out, device=a.device, verbose=a.verbose)
        except Exception as exc:                              # noqa: BLE001
            print(f"[n5-abcheck] {name}: ERROR {exc!r}", flush=True)
            failed.append(name)
            continue
        recs.append(rec)
        if not rec["pass"]:
            failed.append(name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"runs": recs, "failed": failed,
         "pass": bool(recs) and not failed}, indent=2) + "\n")
    print(f"[n5-abcheck] {'PASS' if recs and not failed else 'FAIL'} "
          f"{len(recs)}/{len(names)} runs (failed: {failed})", flush=True)
    return 0 if recs and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
