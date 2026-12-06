"""N5: state-only primal branch-R solver (equivalence, state, CLI plumbing).

Fast tests only (no slow marker): the equivalence problem is a toy lift
(M = 24, 12 input features, 3 tasks x 2 classes) and the CLI test injects
synthetic feature / branch-G blocks, so no dataset is loaded and no MiniRocket
is fitted.  The PREREG_N5b lambda guard (default OFF) has its own section:
bit-identity of the default path, the band rule in isolation, a toy-scale
reproduction of the WISDM t8 edge defect that the guard cures, the
out-of-band no-op and the all-inadmissible fallback.
"""

import json
import pathlib
import types

import numpy as np
import pytest
import torch

from src import n5_primal as n5p
from src import x25_heads as xh

TASKS_N = 3
PER_TASK = 2
N_FIT = 36
N_TST = 24
IN_DIM = 12
M = 24
SEED = 7


# --------------------------------------------------------------------------- #
# toy data: 3 tasks x 2 classes in arrival order
# --------------------------------------------------------------------------- #
def _toy(n_tasks=TASKS_N, per_task=PER_TASK, n_fit=N_FIT, n_tst=N_TST,
         in_dim=IN_DIM, seed=SEED):
    rng = np.random.default_rng(seed)
    n_classes = n_tasks * per_task
    centers = rng.standard_normal((n_classes, in_dim)) * 1.5
    Z_fit, y_fit, Z_tst, y_tst = [], [], [], []
    for c in range(n_classes):
        Z_fit.append(centers[c] + rng.standard_normal((n_fit, in_dim)))
        y_fit.append(np.full(n_fit, c))
        Z_tst.append(centers[c] + rng.standard_normal((n_tst, in_dim)))
        y_tst.append(np.full(n_tst, c))
    return (np.vstack(Z_fit).astype(np.float32), np.concatenate(y_fit),
            np.vstack(Z_tst).astype(np.float32), np.concatenate(y_tst),
            n_classes)


def _task_rows(t, n_fit=N_FIT, per_task=PER_TASK):
    """Row range of task t's fit block (classes are stored in order)."""
    lo = t * per_task * n_fit
    return np.arange(lo, lo + per_task * n_fit)


def _row_buffers(obj, n_rows: int) -> list[str]:
    """Attributes of ``obj`` whose leading dimension holds ``n_rows`` rows."""
    out = []
    for name, val in vars(obj).items():
        shape = None
        if isinstance(val, np.ndarray):
            shape = val.shape
        elif torch.is_tensor(val):
            shape = tuple(val.shape)
        if shape is not None and len(shape) >= 1 and int(shape[0]) == n_rows:
            out.append(name)
    return sorted(out)


# --------------------------------------------------------------------------- #
# (a) primal == dual on weights / predictions / lambda, 3 incremental tasks
# --------------------------------------------------------------------------- #
def test_primal_matches_dual_incremental():
    Z_fit, y_fit, Z_tst, _y_tst, n_classes = _toy()
    n_total = int(y_fit.size)
    grid = xh.GCV_GRID

    dual = xh.MemberLiftRidge(IN_DIM, n_classes, M, SEED, n_fit_max=n_total,
                              grid=grid, device="cpu",
                              eigh_dtype=torch.float64,
                              gram_dtype=torch.float64)
    primal = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, grid=grid,
                                 device="cpu", gram_dtype=np.float64)

    start = 0
    for t in range(TASKS_N):
        rows = _task_rows(t)
        labels = y_fit[rows]
        n_seen = (t + 1) * PER_TASK
        end = dual.lift_into(Z_fit[rows], start)
        dual.add_task(start, end, labels, n_seen)
        primal.add_task(Z_fit[rows], labels, n_seen)
        start = end

        lam_d, W_d, diag_d = dual.solve()
        lam_p, W_p, diag_p = primal.solve()
        assert lam_d == lam_p, (t, lam_d, lam_p)
        assert diag_d["lambda_idx"] == diag_p["lambda_idx"]
        scale = max(float(np.abs(W_d).max()), 1e-12)
        rel = float(np.abs(W_d - W_p).max()) / scale
        assert rel <= 1e-6, (t, rel)

        # same predictions on the toy test rows from both routes
        Wd = torch.from_numpy(W_d.astype(np.float32))
        Wp = torch.from_numpy(W_p.astype(np.float32))
        S_d = (dual.lift(Z_tst) @ Wd).double().numpy()[:, :n_seen]
        S_p = (primal.lift(Z_tst) @ Wp).double().numpy()[:, :n_seen]
        assert np.array_equal(S_d.argmax(axis=1), S_p.argmax(axis=1))

        # the retained state equals the from-scratch joint (G, C) of all rows
        G_ref, C_ref = xh.joint_primal_state(dual.phi[:end].numpy(),
                                             y_fit[:end], n_classes)
        np.testing.assert_allclose(primal.dense_gram(), G_ref,
                                   rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(primal.C, C_ref, rtol=1e-10, atol=1e-8)
        # one classifier per class set, columns in arrival order
        assert primal.C.shape == (M + 1, n_classes)
        assert np.array_equal(primal.C[-1, :n_seen],
                              np.bincount(y_fit[:_task_rows(t)[-1] + 1],
                                          minlength=n_classes)[:n_seen]
                              .astype(np.float64))
    assert primal.n_samples == n_total
    # N5-PACK: the retained Gram is the packed upper triangle, not (M+1)^2
    assert primal.G.shape == ((M + 1) * (M + 2) // 2,)
    assert primal.gram_dtype == np.dtype(np.float64)
    assert primal.dense_gram().shape == (M + 1, M + 1)


# --------------------------------------------------------------------------- #
# (b) no row buffer survives a task
# --------------------------------------------------------------------------- #
def test_primal_keeps_no_row_buffers():
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    n_total = int(y_fit.size)
    dual = xh.MemberLiftRidge(IN_DIM, n_classes, M, SEED, n_fit_max=n_total,
                              grid=xh.GCV_GRID, device="cpu")
    primal = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, device="cpu")

    assert not hasattr(primal, "phi")
    start = 0
    for t in range(TASKS_N):
        rows = _task_rows(t)
        n_seen = (t + 1) * PER_TASK
        end = dual.lift_into(Z_fit[rows], start)
        dual.add_task(start, end, y_fit[rows], n_seen)
        primal.add_task(Z_fit[rows], y_fit[rows], n_seen)
        primal.solve()
        start = end
        cum_rows = end                       # rows of all tasks seen so far
        assert _row_buffers(primal, cum_rows) == [], (
            f"task {t}: primal holds row buffers {_row_buffers(primal, cum_rows)}")
        # the very same check must catch the dual route's buffer
        assert "phi" in _row_buffers(dual, n_total)


# --------------------------------------------------------------------------- #
# (c) --m and --out-dir are honored (synthetic pipeline, no dataset)
# --------------------------------------------------------------------------- #
def _fake_blocks(n_classes=4, per_task=2, n_fit=12, n_tst=8, in_dim=6,
                 seed=3):
    """Synthetic F2 blocks + split in the shape of ``x26_br.features``."""
    n_tasks = n_classes // per_task
    rng = np.random.default_rng(seed)
    y_tr = np.concatenate([np.full(n_fit, c) for c in range(n_classes)])
    y_te = np.concatenate([np.full(n_tst, c) for c in range(n_classes)])
    tasks, fit_idx, test_idx = [], [], []
    for t in range(n_tasks):
        classes = [t * per_task + i for i in range(per_task)]
        tasks.append(classes)
        fit_idx.append(np.concatenate(
            [np.arange(c * n_fit, (c + 1) * n_fit) for c in classes]))
        test_idx.append(np.concatenate(
            [np.arange(c * n_tst, (c + 1) * n_tst) for c in classes]))
    sp = {"order": list(range(n_classes)), "tasks": tasks,
          "pos_of_class": np.arange(n_classes, dtype=np.int64),
          "fit_idx": fit_idx, "test_idx": test_idx, "n_classes": n_classes,
          "n_seen": [per_task * (t + 1) for t in range(n_tasks)]}
    Z_fit = rng.standard_normal((y_tr.size, in_dim)).astype(np.float32)
    Z_tst = rng.standard_normal((y_te.size, in_dim)).astype(np.float32)
    return sp, Z_fit, Z_tst, y_tr, y_te


def _patch_pipeline(monkeypatch, verbose_scores=True):
    """Replace the F2 feature build and branch G with synthetic blocks."""
    from src import n5_ginput, x26_br, x26_rules

    sp, Z_fit, Z_tst, y_tr, y_te = _fake_blocks()
    calls = {"bg": []}

    def fake_features(dataset, order, seed, n_kernels, cache_root, device,
                      batch=64, val_rows=None, verbose=True):
        calls["features"] = {"dataset": dataset, "order": order, "seed": seed}
        params = types.SimpleNamespace(biases=np.zeros(8, np.float32),
                                       dilations=np.zeros(2, np.int64))
        return {"Z_fit": Z_fit.copy(), "Z_tst": Z_tst.copy(), "Z_val": None,
                "sp": sp, "params": params,
                "mean": np.zeros(Z_fit.shape[1]),
                "std": np.ones(Z_fit.shape[1]), "y_tr": y_tr, "y_te": y_te,
                "n_train_rows": int(y_tr.size), "sec_feat": 0.0,
                "cache_hit": False, "cache_dir": ""}

    def fake_branch_g(dataset, order, seed, g_input="AB", device="cpu",
                      n_kernels=0, p=0, max_iter=0, batch=64, verbose=True):
        calls["bg"].append({"dataset": dataset, "order": order, "seed": seed,
                            "g_input": str(g_input), "device": str(device),
                            "n_kernels": int(n_kernels), "p": int(p)})
        n_test = int(y_te.size)
        scores, seen = [], []
        for t in range(len(sp["n_seen"])):
            n_seen = int(sp["n_seen"][t])
            rng = np.random.default_rng(100 + t)
            scores.append(rng.standard_normal((n_test, n_seen)))
            seen.append(np.arange(n_seen, dtype=np.int64))
        return {"scores": scores, "val_scores": None,
                "val_seen": [0, 1], "val_labels": [], "tasks": sp["tasks"],
                "y_test": y_te, "seen_steps": [s.tolist() for s in seen],
                "n_classes": int(sp["n_classes"]), "retained_mib": 1.0,
                "d_raw": 3, "n_kernels": int(n_kernels), "n_dilations": 1,
                "n_ch": 3, "g_input": str(g_input),
                "K_mean": 1.0, "n_fit": int(y_tr.size), "n_tst": n_test,
                "time_feat_sec": 0.0, "time_head_sec": 0.0, "time_sec": 0.0}

    def _no_selection(*_a, **_k):
        raise AssertionError("N5 must not select w on VAL (fixed at 0.75)")

    monkeypatch.setattr(x26_br, "features", fake_features)
    monkeypatch.setattr(n5_ginput, "run_bg", fake_branch_g)
    monkeypatch.setattr(x26_rules, "select_weight", _no_selection)
    monkeypatch.setattr(x26_rules, "select_branch", _no_selection)
    return calls


def test_cli_m_and_out_dir_honored(monkeypatch, tmp_path):
    from src import n5_run

    calls = _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--m", "16", "--dry-run", "--out-dir", str(tmp_path),
                      "--dataset", "har", "--order", "0", "--seed", "0"])
    assert rc == 0
    assert calls["features"] == {"dataset": "har", "order": 0, "seed": 0}
    rdir = tmp_path / "har_o0_s0_dry"
    rec = json.loads((rdir / "metrics.json").read_text())
    assert rec["m"] == 16 and rec["solver"] == "primal"
    assert rec["w"] == 0.75 and rec["rule"] == "R3"
    assert rec["g_input"] == "AB"          # PREREG_N7 default arm
    assert rec["branches"]["B-G"]["g_input"] == "AB"
    assert calls["bg"][-1]["g_input"] == "AB"
    assert calls["bg"][-1]["n_kernels"] == n5_run.DRY_KERNELS
    assert calls["bg"][-1]["p"] == n5_run.DRY_P
    assert set(rec["rules"]) == {"R3"}
    assert rec["rules"]["R3"]["note"].startswith("w = 0.75")
    assert np.isfinite(rec["rules"]["R3"]["final_acc"])
    # memory accounting (requirement 3), N5-PACK: packed upper triangle
    mem = rec["memory"]
    for key in ("mib_state_R", "mib_lift_weights", "mib_G_branch",
                "mib_total_state", "mib_G", "mib_C", "mib_standardizer",
                "mib_labels_counts", "mib_rows_retained", "gram_storage",
                "state_mib", "state_mib_dense", "mib_G_dense"):
        assert key in mem, key
    d = 16 + 1
    packed_mib = d * (d + 1) / 2 * 4 / 2 ** 20
    assert mem["gram_storage"] == "packed_upper_fp32"
    assert mem["mib_G"] == pytest.approx(packed_mib)
    assert mem["mib_G_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert mem["mib_rows_retained"] == 0.0
    assert mem["mib_total_state"] == pytest.approx(
        mem["mib_state_R"] + mem["mib_G_branch"])
    assert mem["state_mib"] == pytest.approx(packed_mib)
    assert mem["state_mib_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert mem["state_mib_dense"] > mem["state_mib"]
    assert rec["state_mib"] == pytest.approx(packed_mib)
    assert rec["state_mib_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert rec["branches"]["B-R"]["gram_storage"] == "packed_upper_fp32"
    # score cache like N4
    z = np.load(rdir / "scores.npz")
    assert {k for k in z.files} == {"G_t0", "G_t1", "R_t0", "R_t1"}
    # no global autograd / thread state left behind for the rest of a session
    assert torch.is_grad_enabled()
    # the default out-dir is <base>/m<M>
    assert n5_run.out_dir_for("results/raw_n5", 10000) == \
        pathlib.Path("results/raw_n5/m10000")


def test_cli_rejects_other_rules():
    from src import n5_run

    assert n5_run.W_R3 == 0.75
    with pytest.raises(SystemExit):
        n5_run.main(["--dry-run", "--rules", "R1"])
    with pytest.raises(SystemExit):
        n5_run.main(["--rules", "R3,R5"])


# --------------------------------------------------------------------------- #
# N5-RFIX MINORs: out-dir in job-list mode, log/pid names, write order, device
# --------------------------------------------------------------------------- #
def test_job_list_out_dir_honored_exactly(monkeypatch, tmp_path):
    """MINOR-2: ``--out-dir`` is verbatim in job-list mode (no second ``m<M>``)."""
    from src import n5_run

    _patch_pipeline(monkeypatch)
    joblist = tmp_path / "jobs.txt"
    joblist.write_text("har 0 0\nuwave 1 2\n")
    got = {}

    def fake_dispatch(jobs, verbose=True, max_parallel=None, use_gpu=True):
        got["jobs"] = jobs
        return 0

    monkeypatch.setattr(n5_run, "dispatch", fake_dispatch)
    monkeypatch.setattr(n5_run, "PID_DIR", tmp_path / "pids")

    rc = n5_run.main(["--job-list", str(joblist), "--m", "64",
                      "--out-dir", str(tmp_path)])
    assert rc == 0
    assert [j["out_dir"] for j in got["jobs"]] == [str(tmp_path)] * 2
    # each run lands directly in <out-dir>/<run_id>, as n5_launch.sh documents
    for j in got["jobs"]:
        assert n5_run.run_dir(j["out_dir"], j["dataset"], j["order"],
                              j["seed"]) == tmp_path / n5_run.run_id(
            j["dataset"], j["order"], j["seed"])

    # without --out-dir the default tree carries m<M> exactly once
    got.clear()
    rc = n5_run.main(["--job-list", str(joblist), "--m", "64"])
    assert rc == 0
    default = n5_run.out_dir_for(n5_run.RESULTS_DIR, 64)
    assert [j["out_dir"] for j in got["jobs"]] == [str(default)] * 2

    # an explicit per-job out_dir still wins over the global tree
    joblist2 = tmp_path / "jobs2.txt"
    (tmp_path / "per_job").mkdir()
    joblist2.write_text(f"har 0 0 primal {tmp_path / 'per_job'}\n")
    got.clear()
    rc = n5_run.main(["--job-list", str(joblist2), "--m", "64",
                      "--out-dir", str(tmp_path)])
    assert rc == 0 and got["jobs"][0]["out_dir"] == str(tmp_path / "per_job")


def test_spawn_log_and_pid_names_include_g_input_and_m(monkeypatch, tmp_path):
    """MINOR-3: jobs differing only in g_input must not share log/pid files."""
    from src import n5_run

    class _FakeProc:
        pid = 4242

        def poll(self):
            return 0

    monkeypatch.setattr(n5_run.subprocess, "Popen", lambda *a, **k: _FakeProc())
    monkeypatch.setattr(n5_run, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(n5_run, "PID_DIR", tmp_path / "pids")
    names = set()
    for g_input in ("n4", "AB"):
        job = {"dataset": "har", "order": 0, "seed": 0, "m": 400,
               "solver": "primal", "g_input": g_input, "rules": ["R3"],
               "dry": True}
        rec = n5_run._spawn(job, gpu_uuid=None, verbose=False)
        assert rec["log"].name == f"n5_har_o0_s0_dry_m400_primal_g{g_input}.log"
        assert rec["pidfile"].name == f"n5_har_o0_s0_dry_m400_primal_g{g_input}.pid"
        names.add((rec["log"].name, rec["pidfile"].name))
        n5_run._close(rec)
    assert len(names) == 2


def test_scores_written_before_metrics(monkeypatch, tmp_path):
    """MINOR-4: scores.npz (atomic temp + rename) precedes metrics.json."""
    from src import n5_run

    _patch_pipeline(monkeypatch)
    seen = {}
    real_save = n5_run._save_scores

    def probe(path, bg, br):
        seen["metrics_exists"] = (path.parent / "metrics.json").exists()
        seen["name"] = path.name
        real_save(path, bg, br)

    monkeypatch.setattr(n5_run, "_save_scores", probe)
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path), "--m", "16"])
    assert rc == 0
    assert seen["metrics_exists"] is False and seen["name"] == "scores.tmp.npz"
    rdir = tmp_path / "har_o0_s0_dry"
    assert (rdir / "scores.npz").is_file() and (rdir / "metrics.json").is_file()
    assert not (rdir / "scores.tmp.npz").exists()
    rec = json.loads((rdir / "metrics.json").read_text())
    assert rec["device"] == "cpu" and rec["cpu_fallback"] is False
    assert rec["device_requested"] == "cpu"


def test_cpu_fallback_flagged_in_metrics(monkeypatch, tmp_path):
    """MINOR-5: a CPU retry of a GPU job is recorded, numerics unchanged."""
    from src import n5_run

    _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path), "--m", "16"])
    assert rc == 0
    base = json.loads((tmp_path / "har_o0_s0_dry" / "metrics.json").read_text())

    job = {"dataset": "har", "order": 0, "seed": 0, "m": 16, "solver": "primal",
           "g_input": "AB", "rules": ["R3"], "dry": True,
           "out_dir": str(tmp_path / "fb"), "cpu_fallback": True}
    rec = n5_run.run_job(job, verbose=False)
    assert rec["cpu_fallback"] is True and rec["device"] == "cpu"
    # only the provenance fields differ
    for key in ("rules", "lambdas", "memory", "gcv_diags"):
        assert json.dumps(rec[key], sort_keys=True) == json.dumps(
            base[key], sort_keys=True), key


# --------------------------------------------------------------------------- #
# N5-AB: branch-G input arm (AB default, n4 = untouched N4)
# --------------------------------------------------------------------------- #
def test_cli_g_input_n4_recorded(monkeypatch, tmp_path):
    from src import n5_run

    assert n5_run.G_INPUT == "AB"
    assert set(n5_run.G_INPUTS) == {"n4", "AB"}
    calls = _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--dry-run", "--g-input", "n4",
                      "--out-dir", str(tmp_path)])
    assert rc == 0
    assert calls["bg"][-1]["g_input"] == "n4"
    rec = json.loads((tmp_path / "har_o0_s0_dry" / "metrics.json").read_text())
    assert rec["g_input"] == "n4"
    assert rec["branches"]["B-G"]["g_input"] == "n4"
    with pytest.raises(SystemExit):
        n5_run.main(["--dry-run", "--g-input", "A"])


def test_ab_branch_g_uses_c_channels_without_whitening(monkeypatch):
    """Arm AB feeds MiniRocket exactly the C normalised channels ``[x]``.

    HAR has 3 TSCIL tasks x 2 classes = 6 synthetic classes here; the channel
    front end runs for real (n2.normalized_blocks, PCA projection, GMM head)
    while ``fit_whitening`` is forced to fail and MiniRocket is stubbed.
    """
    from src import featcache, n5_ginput
    from src import n2_method as n2
    from src import x13_minirocket as mr
    from src import x26_rocket as xr

    C, T, n_per_class = 3, 24, 20
    rng = np.random.default_rng(3)
    y_fit = np.repeat(np.arange(6), n_per_class)
    y_val = np.repeat(np.arange(6), 6)
    y_tst = np.repeat(np.arange(6), 5)
    blocks = {
        "X_fit": rng.standard_normal((y_fit.size, C, T)).astype(np.float32),
        "X_val": rng.standard_normal((y_val.size, C, T)).astype(np.float32),
        "X_tst": rng.standard_normal((y_tst.size, C, T)).astype(np.float32),
        "y_fit": y_fit, "y_val": y_val, "y_tst": y_tst, "n_classes": 6,
    }
    calls = {"fit": [], "mpv0": []}

    def _no_whitening(*_a, **_k):
        raise AssertionError("arm AB must not fit the task-0 ZCA whitening")

    def fake_fit_params(X_fit, n_kernels=10_000, seed=0):
        calls["fit"].append(np.asarray(X_fit).shape)
        return types.SimpleNamespace(n_channels=int(X_fit.shape[1]),
                                     n_timepoints=int(X_fit.shape[2]),
                                     n_dilations=2,
                                     n_features=int(X_fit.shape[1]) * 2)

    def fake_mpv0(X, params, device="cpu", batch=64):
        X = np.asarray(X, dtype=np.float32)
        calls["mpv0"].append(X.shape)
        assert X.shape[1] == C, X.shape
        return np.stack([X.mean(axis=2), np.abs(X).mean(axis=2)], axis=1) \
            .reshape(X.shape[0], 2 * C).astype(np.float32)

    monkeypatch.setattr(featcache, "dev_split", lambda *a, **k: blocks)
    monkeypatch.setattr(n2, "fit_whitening", _no_whitening)
    monkeypatch.setattr(mr, "fit_params", fake_fit_params)
    monkeypatch.setattr(xr, "mpv0", fake_mpv0)

    rec = n5_ginput.run_bg("har", 0, 0, g_input="AB", device="cpu",
                           n_kernels=8, p=4, max_iter=2, verbose=False)
    # MiniRocket saw the C channels only, fitted on the task-0 fit rows
    assert calls["fit"] == [(2 * n_per_class, C, T)]
    assert all(shape[1] == C for shape in calls["mpv0"])
    assert len(calls["mpv0"]) == 3
    assert rec["g_input"] == "AB" and rec["n_ch"] == C
    assert rec["d_raw"] == 2 * C
    assert len(rec["scores"]) == 3
    assert rec["scores"][0].shape == (y_tst.size, 2)
    assert np.isfinite(rec["val_scores"]).all()


def test_g_input_n4_delegates_to_x26_bg(monkeypatch):
    """``n4`` keeps the untouched N4 branch G (one call, no patching)."""
    from src import n5_ginput, x26_bg

    got = {}

    def fake_run_bg(dataset, order, seed, **kw):
        got.update(dataset=dataset, order=order, seed=seed, **kw)
        return {"scores": [np.zeros((2, 2))], "n_ch": None, "retained_mib": 1.0}

    monkeypatch.setattr(x26_bg, "run_bg", fake_run_bg)
    rec = n5_ginput.run_bg("uwave", 1, 2, g_input="n4", device="cpu",
                           n_kernels=7, p=8, max_iter=3, verbose=False)
    assert got == {"dataset": "uwave", "order": 1, "seed": 2, "device": "cpu",
                   "n_kernels": 7, "p": 8, "max_iter": 3, "batch": 64,
                   "verbose": False}
    assert rec["g_input"] == "n4"


# --------------------------------------------------------------------------- #
# extra: ill-conditioned regime (more lift outputs than samples, fp32 state)
# --------------------------------------------------------------------------- #
def test_primal_fp32_state_handles_rank_above_n():
    """Regression for the first rank-cut policy (har E1, M=10000).

    With more lift outputs than fit rows a fp32 Gram shows slightly more
    positive eigenvalues than samples; the GCV identity then needs the
    smallest of them dropped (``signal_directions``), and the selected lambda
    must still match the float64 dual route.
    """
    n_tasks, per_task, n_fit, in_dim, m = 2, 2, 30, 8, 200
    Z_fit, y_fit, *_ = _toy(n_tasks=n_tasks, per_task=per_task, n_fit=n_fit,
                            n_tst=6, in_dim=in_dim, seed=11)
    n_classes = n_tasks * per_task
    dual = xh.MemberLiftRidge(in_dim, n_classes, m, SEED,
                              n_fit_max=int(y_fit.size), grid=xh.GCV_GRID,
                              device="cpu", eigh_dtype=torch.float64,
                              gram_dtype=torch.float64)
    primal = n5p.PrimalLiftRidge(in_dim, n_classes, m, SEED, grid=xh.GCV_GRID,
                                 device="cpu")          # production fp32 state
    start = 0
    for t in range(n_tasks):
        rows = _task_rows(t, n_fit=n_fit, per_task=per_task)
        n_seen = (t + 1) * per_task
        end = dual.lift_into(Z_fit[rows], start)
        dual.add_task(start, end, y_fit[rows], n_seen)
        primal.add_task(Z_fit[rows], y_fit[rows], n_seen)
        start = end
        lam_d, _W_d, diag_d = dual.solve()
        lam_p, W_p, diag_p = primal.solve()
        # the GCV identity needs rank <= n; before the fix this raised on
        # "gap > 0" because the fp32 state showed more positive eigenvalues
        # than samples (n = 60 < d = 201).
        assert diag_p["rank"] <= primal.n_samples
        assert diag_p["eigenvalues"] == m + 1
        assert diag_p["rank"] > 0 and np.isfinite(W_p).all()
        assert 0.0 < diag_p["df"] < primal.n_samples
        if t == n_tasks - 1:
            # At the interpolating first task (exactly n < d, residual zero)
            # GCV is degenerate (the dual lands on the grid edge); on the
            # regularised last task both routes must pick the same lambda.
            assert lam_d == lam_p, (t, lam_d, lam_p)
    assert primal.n_samples == int(y_fit.size)


# --------------------------------------------------------------------------- #
# extra: the primal GCV curve equals the dual one on the same problem
# --------------------------------------------------------------------------- #
def test_primal_gcv_matches_dual_curves():
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy(n_tasks=2)
    dual = xh.MemberLiftRidge(IN_DIM, n_classes, M, SEED,
                              n_fit_max=int(y_fit.size), grid=xh.GCV_GRID,
                              device="cpu", eigh_dtype=torch.float64,
                              gram_dtype=torch.float64)
    primal = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED,
                                 device="cpu", gram_dtype=np.float64)
    rows = np.arange(int(y_fit.size))
    dual.lift_into(Z_fit[rows], 0)
    dual.add_task(0, rows.size, y_fit, n_classes)
    primal.add_task(Z_fit[rows], y_fit, n_classes)

    Phi = dual.phi[:rows.size]
    S, U = torch.linalg.eigh(Phi.double() @ Phi.double().T)
    Gv = U.double().T @ torch.from_numpy(
        xh.one_hot(y_fit, n_classes))
    dual_curves = xh.gcv_curves_gv(S.clamp(min=0.0), Gv, rows.size,
                                   xh.GCV_GRID)

    Sp, Up = n5p.eigh_primal(primal.dense_gram())
    Sp = np.clip(Sp, 0.0, None)
    Bp = Up.T @ primal.C
    prim_curves = n5p.gcv_curves_primal(Sp, Bp, primal.n_samples, xh.GCV_GRID)

    np.testing.assert_allclose(prim_curves["gcv"], dual_curves["gcv"],
                               rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(prim_curves["df"], dual_curves["df"],
                               rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(prim_curves["rss"], dual_curves["rss"],
                               rtol=1e-8, atol=1e-8)


# --------------------------------------------------------------------------- #
# N5-FIX regression: n < d, near-rank-deficient fp32 state (rss0 identity)
# --------------------------------------------------------------------------- #
def test_primal_fp32_n_lt_d_ill_conditioned_matches_dual():
    """N5-FIX: the n < d fp32 regime where the old difference-form rss0
    flipped the GCV lambda.

    Construction (fixed seed): ``n = 180`` fit rows lifted to ``d = 191``
    (full row rank: the 240 input dims exceed n; ReLU-lifted), so the exact
    least-squares residual is *zero*.  The fp32 Gram state is
    near-rank-deficient: it shows more positive eigenvalues than samples
    (round-off of the accumulated outer products, the wisdm o0 s0 t6
    signature) and the raw difference form ``n - sum B^2/s`` over the kept
    spectrum evaluates to a non-zero round-off value instead of the exact
    zero -- the ill-conditioning.  On the bitwise-reproduced E1 states
    (experiments/logs/n5_fix_diag_cuda.log) this difference form produced
    a spurious 95x GCV dip at the grid edge (wisdm t6: lambda 1e-3 instead
    of the dual route's 562.3); at this toy scale the flip margin is thin
    (the deep reproduction needs the 10001-dim states) but the old policy
    still misses the production dual route's lambda while the fixed
    primal matches it exactly.
    """
    from src.x9_gcv import _curves_from_spectrum

    seed, m, n0, in_dim, scale0 = 34, 190, 90, 240, 0.5
    rng = np.random.default_rng(seed)
    n_classes = 4
    half0 = n0 // 2
    Z0 = np.vstack([
        scale0 * rng.standard_normal((half0, in_dim)) + 6.0,
        scale0 * rng.standard_normal((n0 - half0, in_dim)) - 6.0,
    ])
    y0 = np.concatenate([np.zeros(half0, np.int64),
                         np.ones(n0 - half0, np.int64)])
    Z1 = np.vstack([
        scale0 * rng.standard_normal((half0, in_dim)) + 8.0,
        scale0 * rng.standard_normal((n0 - half0, in_dim)) - 8.0,
    ])
    y1 = np.concatenate([np.full(half0, 2, np.int64),
                         np.full(n0 - half0, 3, np.int64)])
    Z_fit = np.vstack([Z0, Z1]).astype(np.float32)
    y_fit = np.concatenate([y0, y1])
    n = int(y_fit.size)
    d = m + 1
    assert n < d and in_dim > n            # n < d, full-row-rank capable

    # production dual route: fp32 Gram K, fp32 eigh (x25 defaults)
    dual = xh.MemberLiftRidge(in_dim, n_classes, m, seed, n_fit_max=n,
                              grid=xh.GCV_GRID, device="cpu")
    dual.lift_into(Z_fit, 0)
    dual.add_task(0, n, y_fit, n_classes)
    lam_dual, _W_d, _diag_d = dual.solve()

    # production primal route: fp32 state, fp64 eigh, rss0 identity (N5-FIX)
    primal = n5p.PrimalLiftRidge(in_dim, n_classes, m, seed,
                                 grid=xh.GCV_GRID, device="cpu")
    primal.add_task(Z_fit, y_fit, n_classes)
    lam_new, _W_n, diag_n = primal.solve()
    assert diag_n["rss0_mode"] == "zero-identity" and diag_n["rss0"] == 0.0

    S, U = n5p.eigh_primal(primal.dense_gram())
    S = np.clip(S, 0.0, None)
    B = U.T @ primal.C
    pos = n5p.signal_directions(S, n)

    # the ill-conditioning, demonstrated: the exact LS residual is 0, but
    # the difference form over the kept fp32 spectrum is round-off, not 0
    npos = int((S > 0).sum())
    assert npos > n, "expected the fp32 state's excess positive directions"
    off = np.longdouble(n) - np.sum(
        (B[pos] * B[pos]).astype(np.longdouble)
        / S[pos].astype(np.longdouble)[:, None])
    assert abs(float(off)) > 1e-6, float(off)

    # the old difference-form policy misses the dual lambda on this state
    old = _curves_from_spectrum(S[pos], B[pos], n, xh.GCV_GRID)
    lam_old = float(xh.GCV_GRID[int(np.argmin(old["gcv"]))])
    assert lam_old != lam_dual, (lam_old, lam_dual)

    # the fixed primal picks the production dual's grid point
    assert lam_new == lam_dual, (lam_new, lam_dual)


# --------------------------------------------------------------------------- #
# N5-RANK: the rss0 key is the dimension + the data guard, not the rank
# --------------------------------------------------------------------------- #
def test_gcv_curves_primal_mode_follows_dimension_and_guard():
    """``zero-identity`` iff ``n <= d`` and the data guard saw no deficiency."""
    from src.x9_gcv import _curves_from_spectrum

    rng = np.random.default_rng(0)
    n, d = 6, 9
    B = rng.standard_normal((d, 2))
    big = np.linspace(10.0, 1.0, n)
    # n <= d, no evidence: identity, exact residual 0
    cur = n5p.gcv_curves_primal(np.concatenate([big, np.zeros(d - n)]), B,
                                n, xh.GCV_GRID)
    assert cur["rss0_mode"] == "zero-identity" and cur["rss0"] == 0.0
    assert cur["rss0_reason"] == "n<=d, no-dup-evidence"
    # n <= d and the fp32 state lost a direction to round-off: the rank is
    # unreliable, the dimension key keeps the identity (N5-RANK)
    S_def = np.concatenate([big[:-1], np.zeros(d - n + 1)])
    cur = n5p.gcv_curves_primal(S_def, B, n, xh.GCV_GRID)
    assert cur["rss0_mode"] == "zero-identity" and cur["rss0"] == 0.0
    # the same state with a data-guard hit: x9 stable form, bit-for-bit
    cur = n5p.gcv_curves_primal(S_def, B, n, xh.GCV_GRID,
                                rank_deficient_evidence=True)
    assert cur["rss0_mode"] == "x9-stable" and "rss0" not in cur
    assert cur["rss0_reason"] == "dup-evidence"
    pos = n5p.signal_directions(S_def, n)
    ref = _curves_from_spectrum(S_def[pos], B[pos], n, xh.GCV_GRID)
    np.testing.assert_array_equal(cur["gcv"], ref["gcv"])
    np.testing.assert_array_equal(cur["rss"] + 0.0, ref["rss"])
    np.testing.assert_array_equal(cur["df"], ref["df"])
    # n > d stays on the x9 stable form whatever the guard says
    n2, d2 = 12, 9
    S2 = np.linspace(10.0, 1.0, d2)
    cur = n5p.gcv_curves_primal(S2, rng.standard_normal((d2, 2)), n2,
                                xh.GCV_GRID)
    assert cur["rss0_mode"] == "x9-stable" and cur["rss0_reason"] == "n>d"


def _duplicate_conflicting_rows(n_distinct=5, reps=8, in_dim=8, seed=3):
    """``n_distinct * reps`` lifted rows; copies of one row alternate labels."""
    rng = np.random.default_rng(seed)
    centers = 2.0 * rng.standard_normal((n_distinct, in_dim))
    Z = np.repeat(centers, reps, axis=0).astype(np.float32)
    y = np.tile(np.arange(reps) % 2, n_distinct).astype(np.int64)
    assert Z.shape[0] == y.size and np.unique(y).size == 2
    return Z, y


def test_rank_below_n_takes_x9_fallback_and_matches_dual():
    """N5-RANK: duplicate rows are caught by the data guard, not by the rank.

    ``n = 40`` rows lifted to ``d = 61`` but built from only 5 distinct inputs,
    each duplicated 8 times with alternating labels: the lift is bit-identical
    for the copies (flat sensor windows), so ``rank(Phi) <= 5 < n`` and the
    least-squares residual is real -- exactly ``n / 2 = 20``, since half of every
    duplicate pair carries the other class.  The interpolating identity
    ``rss0 := 0`` would be wrong here; the guard trips (35 duplicate rows in the
    task) and the primal route takes the x9 form, selecting the production dual
    route's lambda.
    """
    seed, m, in_dim = 3, 60, 8
    Z, y = _duplicate_conflicting_rows(seed=seed)
    n = int(y.size)
    assert n < m + 1                       # n <= d: the dimension key holds

    dual = xh.MemberLiftRidge(in_dim, 2, m, seed, n_fit_max=n,
                              grid=xh.GCV_GRID, device="cpu")
    dual.lift_into(Z, 0)
    dual.add_task(0, n, y, 2)
    lam_d, W_d, _diag_d = dual.solve()

    primal = n5p.PrimalLiftRidge(in_dim, 2, m, seed, grid=xh.GCV_GRID,
                                 device="cpu")      # production fp32 state
    primal.add_task(Z, y, 2)
    lam_p, W_p, diag_p = primal.solve()

    # the guard is what selects the fallback (rank < n here as well)
    assert primal.rank_deficient_evidence is True
    assert primal.dup_rows == [n - 5]
    assert diag_p["rank"] < n
    assert diag_p["rss0_mode"] == "x9-stable" and diag_p["rss0"] is None
    assert diag_p["dup_rows_in_task"] == n - 5
    assert diag_p["rss0_reason"] == "dup-evidence"

    # the residual the identity would have discarded is real and recovered
    S, U = n5p.eigh_primal(primal.dense_gram())
    S = np.clip(S, 0.0, None)
    B = U.T @ primal.C[:, :2]
    pos = n5p.signal_directions(S, n)
    rss0 = float(np.longdouble(n) - np.sum(
        (B[pos] ** 2).astype(np.longdouble)
        / S[pos].astype(np.longdouble)[:, None]))
    assert rss0 == pytest.approx(n / 2.0, rel=1e-4)

    # same lambda, same weights as the dual route on the same rows
    assert lam_p == lam_d, (lam_p, lam_d)
    scale = max(float(np.abs(W_d).max()), 1e-12)
    assert float(np.abs(W_d - W_p).max()) / scale <= 1e-5


# --------------------------------------------------------------------------- #
# N5-RANK data guard: proportional / zero rows trip the fallback
# --------------------------------------------------------------------------- #
def test_data_guard_counts_and_proportional_rows():
    """The guard counts duplicates, positive multiples and zero rows only.

    A negative multiple is not flagged: ``relu(-a z R)`` is not proportional
    to ``relu(z R)``, so it cannot produce a rank-deficient lift by that route.
    """
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((24, 6)).astype(np.float32)
    assert n5p.duplicate_row_count(Z) == 0

    Zp = Z.copy()
    Zp[7] = np.float32(2.5) * Zp[3]          # positive multiple, not a copy
    assert not np.array_equal(Zp[7], Zp[3])
    assert n5p.duplicate_row_count(Zp) == 1

    Zd = Z.copy()
    Zd[9] = Zd[2]                            # exact duplicate
    assert n5p.duplicate_row_count(Zd) == 1

    Zn = Z.copy()
    Zn[5] = np.float32(-3.0) * Zn[1]         # negative multiple: not flagged
    assert n5p.duplicate_row_count(Zn) == 0

    Zz = Z.copy()
    Zz[4] = 0.0                              # all-zero row adds no direction
    assert n5p.duplicate_row_count(Zz) == 1

    # the flag is sticky and drives the rss0 regime of the solver
    y = (np.arange(24) % 2).astype(np.int64)
    primal = n5p.PrimalLiftRidge(6, 4, 40, 5, grid=xh.GCV_GRID, device="cpu")
    primal.add_task(Zp, y, 2)
    _lam, _W, diag = primal.solve()
    assert primal.rank_deficient_evidence is True and primal.dup_rows == [1]
    assert diag["rss0_mode"] == "x9-stable"
    assert diag["rss0_reason"] == "dup-evidence"
    assert diag["dup_rows_in_task"] == 1
    # the next task is clean, but the evidence is sticky
    primal.add_task(Z, y + 2, 4)
    _lam2, _W2, diag2 = primal.solve()
    assert diag2["rss0_mode"] == "x9-stable" and diag2["dup_rows_in_task"] == 0

    # a clean block keeps the interpolating identity (n <= d, no evidence)
    clean = n5p.PrimalLiftRidge(6, 2, 40, 5, grid=xh.GCV_GRID, device="cpu")
    clean.add_task(Z, y, 2)
    _lam3, _W3, diag3 = clean.solve()
    assert clean.rank_deficient_evidence is False and clean.dup_rows == [0]
    assert diag3["rss0_mode"] == "zero-identity"
    assert diag3["dup_rows_in_task"] == 0 and diag3["rss0"] == 0.0


# --------------------------------------------------------------------------- #
# N5-PACK (D22): the retained Gram is the packed upper triangle
# --------------------------------------------------------------------------- #
def test_memory_accounting_packed_primal_and_dense_dual():
    """Packed sizes on the primal route; the dual route stays dense."""
    m, d = 400, 401
    mib_packed = (d * (d + 1) // 2) * 4 / 2 ** 20
    mem = n5p.memory_accounting(m=m, n_classes=6, d_raw=504,
                                rows_retained=0, solver="primal")
    assert mem["gram_storage"] == "packed_upper_fp32"
    assert mem["mib_G"] == pytest.approx(mib_packed)
    assert mem["state_mib"] == pytest.approx(mib_packed)
    assert mem["mib_G_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert mem["state_mib_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    # the packed triangle is 1 - 1/(d+1) of the dense block
    assert mem["state_mib"] / mem["state_mib_dense"] == pytest.approx(
        (d + 1) / (2 * d))
    # the dual route (untouched N4 code) really keeps the dense K
    dual = n5p.memory_accounting(m=m, n_classes=6, d_raw=504,
                                 rows_retained=0, solver="dual")
    assert dual["gram_storage"] == "dense_fp32"
    assert dual["mib_G"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert dual["state_mib"] == pytest.approx(dual["state_mib_dense"])


def test_packed_upper_roundtrip_layout_and_accumulation():
    """The packed layout round-trips a symmetric matrix and accumulates."""
    rng = np.random.default_rng(1)
    d = 7
    A = rng.standard_normal((d, d)).astype(np.float32)
    A = A + A.T                                   # exactly symmetric fp32
    packed = np.zeros(n5p.gram_packed_size(d), dtype=np.float32)
    assert packed.size == d * (d + 1) // 2
    # add the matrix in column blocks, as the fold-in does
    for j0, wid in ((0, 3), (3, 4)):
        n5p.gram_packed_add(packed, np.ascontiguousarray(A[:, j0:j0 + wid]),
                            d, j0)
    # row-major upper triangle: position 0 is G[0, 0], 1 is G[0, 1], ...
    assert packed[0] == A[0, 0] and packed[1] == A[0, 1]
    assert packed[d] == A[1, 1] and packed[-1] == A[d - 1, d - 1]
    np.testing.assert_array_equal(n5p.gram_packed_dense(packed, d), A)
    # the float64 unpack is the same numbers, converted exactly
    np.testing.assert_array_equal(
        n5p.gram_packed_dense(packed, d, np.float64), A.astype(np.float64))
    # a second identical accumulation doubles every element (x + x is exact)
    for j0, wid in ((0, 3), (3, 4)):
        n5p.gram_packed_add(packed, np.ascontiguousarray(A[:, j0:j0 + wid]),
                            d, j0)
    np.testing.assert_array_equal(n5p.gram_packed_dense(packed, d), A + A)


def test_packed_gram_matches_dense_path_bit_for_bit():
    """N5-PACK: packed->dense == the dense-path state, and solves are identical.

    Uses the production fp32 state (three tasks x 72 rows, ``M = 200`` so the
    first tasks run the ``n <= d`` identity and the last one the ``n > d``
    stable form).  The dense reference is the pre-N5-PACK accumulation loop.
    """
    n_tasks, m = 3, 200
    Z_fit, y_fit, Z_tst, _y_tst, n_classes = _toy(n_tasks=n_tasks,
                                                  n_fit=N_FIT)
    primal = n5p.PrimalLiftRidge(IN_DIM, n_classes, m, SEED,
                                 grid=xh.GCV_GRID, device="cpu")
    assert primal.gram_dtype == np.dtype(np.float32)     # production state
    d = primal.d
    G_dense = np.zeros((d, d), dtype=np.float32)      # the old retained state
    modes = []
    for t in range(n_tasks):
        rows = _task_rows(t)
        n_seen = (t + 1) * PER_TASK
        Phi = primal.lift(Z_fit[rows])                # identical lift
        # pre-N5-PACK fold: full dense column blocks, fp32
        for j0 in range(0, d, n5p.GRAM_CHUNK):
            j1 = min(j0 + n5p.GRAM_CHUNK, d)
            G_dense[:, j0:j1] += (Phi.T @ Phi[:, j0:j1]).cpu().numpy()
        primal.add_task(Z_fit[rows], y_fit[rows], n_seen)

        # the reconstruction is the dense state, bit for bit (both dtypes)
        np.testing.assert_array_equal(primal.dense_gram(np.float32), G_dense)
        np.testing.assert_array_equal(primal.dense_gram(np.float64),
                                      G_dense.astype(np.float64))

        lam, W, diag = primal.solve()
        modes.append(diag["rss0_mode"])

        # the pre-N5-PACK solve on that dense state: same functions, so any
        # difference would come from the packing alone
        S, U = n5p.eigh_primal(G_dense.copy())        # overwrites its input
        S = np.clip(S, 0.0, None)
        B = U.T @ primal.C[:, :n_seen]
        curves = n5p.gcv_curves_primal(
            S, B, primal.n_samples, xh.GCV_GRID,
            rank_deficient_evidence=bool(primal.rank_deficient_evidence))
        idx = int(np.argmin(curves["gcv"]))
        assert lam == float(xh.GCV_GRID[idx]) and diag["lambda_idx"] == idx
        pos = n5p.signal_directions(S, primal.n_samples)
        inv = np.zeros_like(S)
        inv[pos] = 1.0 / (S[pos] + lam)
        W_ref = np.ascontiguousarray(U @ (B * inv[:, None]), dtype=np.float64)
        np.testing.assert_array_equal(W, W_ref)

        # predictions: the float32 weights scored on the same lift rows
        P = primal.lift(Z_tst)
        S_p = (P @ torch.from_numpy(W.astype(np.float32))).double().numpy()
        S_r = (P @ torch.from_numpy(W_ref.astype(np.float32))).double().numpy()
        np.testing.assert_array_equal(S_p, S_r)
        np.testing.assert_array_equal(S_p.argmax(axis=1), S_r.argmax(axis=1))
        del Phi, P
    # both rss0 regimes were exercised: n <= d then n > d
    assert modes == ["zero-identity", "zero-identity", "x9-stable"], modes


def test_packed_state_keeps_no_dense_gram_between_tasks():
    """N5-PACK: no dense ``(M+1)^2`` array survives ``add_task`` / ``solve``."""
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    primal = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, device="cpu")
    d = primal.d
    dense_bytes = 4 * d * d

    def _arrays():
        for name, val in vars(primal).items():
            if isinstance(val, np.ndarray):
                yield name, tuple(val.shape), int(val.nbytes)
            elif torch.is_tensor(val):
                yield name, tuple(val.shape), int(val.numel() * val.element_size())

    def check(tag):
        # the retained Gram is the 1-D packed triangle, never a dense block
        assert primal.G.ndim == 1, tag
        assert primal.G.shape == (d * (d + 1) // 2,), tag
        assert primal.G.nbytes == 4 * (d * (d + 1) // 2), tag
        assert primal.gram_storage == n5p.GRAM_STORAGE, tag
        for name, shape, nbytes in _arrays():
            assert shape != (d, d), (tag, name, shape)
            assert nbytes < dense_bytes, (tag, name, shape, nbytes)
        # the accounted state is exactly the packed arrays
        assert primal.state_bytes() == int(primal.G.nbytes + primal.C.nbytes
                                          + primal.class_counts.nbytes)
        assert primal.state_mib() < primal.state_mib_dense()

    check("fresh")
    for t in range(TASKS_N):
        rows = _task_rows(t)
        primal.add_task(Z_fit[rows], y_fit[rows], (t + 1) * PER_TASK)
        check(f"task {t} fold-in")
        _lam, _W, diag = primal.solve()
        check(f"task {t} solve")
        assert diag["gram_storage"] == n5p.GRAM_STORAGE
        assert diag["G_packed_mib"] == pytest.approx(
            primal.G.nbytes / 2 ** 20)
        assert diag["G_solve_mib"] == pytest.approx(d * d * 4 / 2 ** 20)
        assert diag["G_packed_mib"] < diag["G_solve_mib"]




# --------------------------------------------------------------------------- #
# N5-LFIX: branch-G arm is explicit; pre-registered grid in one launcher call
# --------------------------------------------------------------------------- #
def test_prereg_grid_composition_order_and_paths(tmp_path):
    """225 jobs, PREREG_N5 composition, queue order, per-M run directories."""
    from src import n5_run

    jobs = n5_run.prereg_grid(base_out_dir=tmp_path, g_input="n4")
    assert len(jobs) == 225
    # no duplicate cell, and every job is primal / n4 / R3
    keys = [(j["dataset"], j["order"], j["seed"], j["m"]) for j in jobs]
    assert len(set(keys)) == 225
    assert {j["solver"] for j in jobs} == {"primal"}
    assert {j["g_input"] for j in jobs} == {"n4"}
    assert {tuple(j["rules"]) for j in jobs} == {("R3",)}
    # composition: 125 confirmatory + 100 curve (4 widths x 25 cells)
    conf = [j for j in jobs if j["m"] == 15_000]
    curve = [j for j in jobs if j["m"] != 15_000]
    assert len(conf) == 125 and len(curve) == 100
    assert {(j["dataset"], j["order"], j["seed"]) for j in conf} == {
        (d, o, s) for d in n5_run.DATASETS
        for o in range(5) for s in range(5)}
    assert {j["m"] for j in curve} == {2500, 5000, 10000, 20000}
    assert all(j["seed"] == 0 for j in curve)
    assert len({(j["m"], j["dataset"], j["order"]) for j in curve}) == 100

    # queue order: M=10k wisdm+grabmyo first, then the 125 confirmatory, then
    # the remaining curve cells (verified on the order dispatch actually uses)
    queued = n5_run._queue_order(jobs)
    assert [j["prio"] for j in queued] == list(range(225))
    head = queued[:10]
    assert {j["dataset"] for j in head} == {"wisdm", "grabmyo"}
    assert {j["m"] for j in head} == {10_000}
    assert {j["order"] for j in head} == set(range(5))
    assert all(j["m"] == 15_000 for j in queued[10:135])
    assert all(j["m"] in (2500, 5000, 10000, 20000) for j in queued[135:])
    # the 10k wisdm/grabmyo cells appear exactly once, in the head
    tail_10k = [j for j in queued[135:] if j["m"] == 10_000]
    assert {j["dataset"] for j in tail_10k} == {"har", "uwave", "dailysports"}

    # per-job out_dir carries m<M>: widths never share a run directory
    for job in jobs:
        assert job["out_dir"] == str(tmp_path / f"m{job['m']}")


def test_gen_grid_and_print_jobs_cli(tmp_path, capsys):
    """--gen-grid writes the queue; --print-jobs shows count + first 12 only."""
    from src import n5_run

    path = tmp_path / "grid" / "jobs.json"
    rc = n5_run.main(["--gen-grid", str(path), "--g-input", "n4",
                      "--out-dir", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert rc == 0 and path.is_file()
    assert "225 jobs" in out
    written = json.loads(path.read_text())["jobs"]
    assert len(written) == 225 and written[0]["m"] == 10_000
    assert written[0]["out_dir"] == str(tmp_path / "runs" / "m10000")

    rc = n5_run.main(["--print-jobs", str(path), "--g-input", "n4",
                      "--out-dir", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert rc == 0
    import re

    preview = re.findall(r"^\s*\[n5\]\s+(\d+)\. (.+)$", out, flags=re.M)
    assert [int(i) for i, _ in preview] == list(range(1, 13))
    assert "225 jobs" in out
    # the preview is the dispatch queue order, not the file order
    queued = n5_run._queue_order(n5_run.read_job_list(path))
    for (_i, line), job in zip(preview, queued[:12]):
        assert line == n5_run.job_summary(job)


def test_queue_order_keeps_legacy_priority_without_prio():
    """Text job lists (no ``prio``) keep the N4 slowest-first order."""
    from src import n5_run

    jobs = [{"dataset": d, "order": 0, "seed": 0, "m": 400,
             "solver": "primal"} for d in n5_run.DATASETS]
    assert [j["dataset"] for j in n5_run._queue_order(jobs)] == list(
        n5_run.DATASET_PRIO)


def _launcher(*args, env=None):
    import os
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    e = dict(os.environ)
    e.pop("N5_G_INPUT", None)
    e.update(env or {})
    return subprocess.run(["bash", str(root / "scripts" / "n5_launch.sh"),
                           *args], cwd=str(root), env=e, text=True,
                          capture_output=True, timeout=300)


def test_launcher_refuses_without_explicit_g_input(tmp_path):
    """BLOCKER-1/R2: no silent branch-G default -- g_input must be explicit."""
    res = _launcher("--grid", "--dry-run", "--out-dir", str(tmp_path))
    assert res.returncode != 0
    assert "g-input" in (res.stderr + res.stdout)
    assert not (tmp_path / "jobs_n5_prereg.json").exists()

    bad = _launcher("--grid", "--dry-run", "--out-dir", str(tmp_path),
                    "--g-input", "zz")
    assert bad.returncode != 0 and "n4 or AB" in bad.stderr
    assert not (tmp_path / "jobs_n5_prereg.json").exists()


def test_launcher_dry_run_grid_shows_225_and_first_12(tmp_path):
    """``--grid --dry-run`` prints the job count and 12 jobs; launches nothing."""
    res = _launcher("--grid", "--dry-run", "--out-dir", str(tmp_path),
                    "--g-input", "n4")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "225 jobs" in res.stdout
    assert res.stdout.count("g=n4") >= 12
    assert "dry-run: nothing launched" in res.stdout
    grid = json.loads((tmp_path / "jobs_n5_prereg.json").read_text())
    assert len(grid["jobs"]) == 225
    # no supervisor pid / per-run log was created by the dry-run
    assert not list((tmp_path).rglob("metrics.json"))


# --------------------------------------------------------------------------- #
# N5B: PREREG_N5b lambda guard (default OFF; --lambda-guard n5b opts in)
# --------------------------------------------------------------------------- #
GUARD_KEYS = ("guard_band", "guard_bound", "guard_fallback",
              "n_inadmissible", "guard_lambda_idx_orig")


def _guard_edge_state(seed=3, m=240, n_half=100, in_dim=240, scale0=1.0):
    """In-band fp32 state with the WISDM t8 signature, at toy scale.

    Two blocks of ``n_half`` rows (2 classes each) lifted to ``d = m + 1``
    with ``n / d = 200 / 241 = 0.830`` (in the PREREG_N5b band); the last row
    of the first block is an exact same-label duplicate of another row of
    its class, which trips the sticky N5-RANK data guard, so the solver
    runs the x9-stable
    difference form on an ``n <= d`` state -- and its ``RSS_0`` base
    collapses to the fp32 round-off floor, dragging the unguarded GCV
    argmin onto the grid edge (edge dip ~8.5x vs the interior minimum,
    found by a seed/size probe).  This is exactly the reproduced wisdm
    o0 s1/s2/s4 t8 defect (``experiments/reports/n5b_diag.md``).
    """
    rng = np.random.default_rng(seed)
    half0 = n_half // 2
    Z0 = np.vstack([
        scale0 * rng.standard_normal((half0, in_dim)) + 6.0,
        scale0 * rng.standard_normal((n_half - half0, in_dim)) - 6.0,
    ])
    y0 = np.concatenate([np.zeros(half0, np.int64),
                         np.ones(n_half - half0, np.int64)])
    Z1 = np.vstack([
        scale0 * rng.standard_normal((half0, in_dim)) + 8.0,
        scale0 * rng.standard_normal((n_half - half0, in_dim)) - 8.0,
    ])
    y1 = np.concatenate([np.full(half0, 2, np.int64),
                         np.full(n_half - half0, 3, np.int64)])
    Z_fit = np.vstack([Z0, Z1]).astype(np.float32)
    Z_fit[n_half - 1] = Z_fit[n_half - 3]   # same-label duplicate (class 1):
    return Z_fit, np.concatenate([y0, y1])   # guard evidence only


def test_lambda_guard_off_keeps_behaviour_bit_identical():
    """Default ``none``: choice, weights and record are the pre-N5B ones.

    The reference is the recomputation the pre-N5B code performed on the
    same state (curves -> argmin -> weights from the eigensystem); any
    change the guard introduced into the default path shows here bit for
    bit, and the record carries no guard fields at all.
    """
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    mem = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, device="cpu")
    assert mem.lambda_guard == "none"
    assert n5p.LAMBDA_GUARDS == ("none", "n5b")
    for t in range(TASKS_N):
        rows = _task_rows(t)
        mem.add_task(Z_fit[rows], y_fit[rows], (t + 1) * PER_TASK)
        lam, W, diag = mem.solve()
        S, U = n5p.eigh_primal(mem.dense_gram(np.float64))
        S = np.clip(S, 0.0, None)
        B = U.T @ np.ascontiguousarray(mem.C[:, :mem.n_seen])
        curves = n5p.gcv_curves_primal(
            S, B, mem.n_samples, xh.GCV_GRID,
            rank_deficient_evidence=bool(mem.rank_deficient_evidence))
        idx = int(np.argmin(curves["gcv"]))
        assert diag["lambda_idx"] == idx and lam == float(xh.GCV_GRID[idx])
        pos = n5p.signal_directions(S, mem.n_samples)
        inv = np.zeros_like(S)
        inv[pos] = 1.0 / (S[pos] + lam)
        W_ref = np.ascontiguousarray(U @ (B * inv[:, None]),
                                     dtype=np.float64)
        np.testing.assert_array_equal(W, W_ref)
        for key in GUARD_KEYS:
            assert key not in diag, key


def test_apply_lambda_guard_band_move_tie_and_fallback():
    """The rule in isolation: band gate, move, tie rule, no-move, fallback."""
    k = int(xh.GCV_GRID.size)
    d_in = 241
    gcv = np.linspace(1.0, 2.0, k)
    gcv[3] = 0.5
    rss_edge = np.full(k, 0.1)
    rss_edge[:4] = 1e-9                    # round-off-level edge points

    # out of band, below (n/d = 100/241) and above (n/d = 2500/241): no
    # effect even with round-off rss everywhere, nothing recorded as moved
    for n in (100, 2500):
        out = n5p.apply_lambda_guard(gcv, np.zeros(k), n, d_in, float(n))
        assert out == {"idx": 3, "band": False, "idx_orig": 3,
                       "n_inadmissible": 0, "fallback": False,
                       "bound": False}
    # the band bounds are inclusive: n/d = 192/240 = 0.8 exactly
    out = n5p.apply_lambda_guard(gcv, rss_edge, 192, 240, 192.0)
    assert out["band"] is True and out["n_inadmissible"] == 4

    # in band: the round-off edge minimum is inadmissible, the pick moves
    # to the interior minimum, ties resolved to the smallest lambda
    n = 200                                  # n/d = 0.830
    gcv_edge = np.linspace(1.0, 2.0, k)
    gcv_edge[0] = 0.10                       # the round-off edge dip
    gcv_edge[5] = gcv_edge[12] = 0.50        # tied interior minima
    out = n5p.apply_lambda_guard(gcv_edge, rss_edge, n, d_in, float(n))
    assert out["band"] is True and out["bound"] is True
    assert out["fallback"] is False
    assert out["idx_orig"] == 0 and out["idx"] == 5      # smallest of the tie
    assert out["n_inadmissible"] == 4

    # in band but the chosen point itself admissible: no move, even though
    # other grid points are inadmissible
    gcv_adm = np.linspace(1.0, 2.0, k)
    gcv_adm[7] = 0.4
    out = n5p.apply_lambda_guard(gcv_adm, rss_edge, n, d_in, float(n))
    assert out["bound"] is False and out["idx"] == 7 and out["idx_orig"] == 7
    assert out["n_inadmissible"] == 4

    # every point inadmissible: the original choice stands, logged
    out = n5p.apply_lambda_guard(gcv_adm, np.full(k, 1e-12), n, d_in,
                                 float(n))
    assert out["band"] is True and out["fallback"] is True
    assert out["bound"] is False and out["idx"] == 7 == out["idx_orig"]
    assert out["n_inadmissible"] == k


def test_lambda_guard_n5b_moves_in_band_edge_pick_to_interior():
    """End to end: the reproduced wisdm defect is cured by the n5b guard.

    The unguarded solver picks the grid edge (idx 0, round-off RSS); with
    ``lambda_guard="n5b"`` the pick moves to an admissible interior point,
    exactly the argmin over the admissible grid.
    """
    Z_fit, y_fit = _guard_edge_state()
    n = int(y_fit.size)
    d = 240 + 1
    assert n5p.GUARD_BAND[0] <= n / d <= n5p.GUARD_BAND[1]
    off = n5p.PrimalLiftRidge(240, 4, 240, 3, grid=xh.GCV_GRID, device="cpu")
    on = n5p.PrimalLiftRidge(240, 4, 240, 3, grid=xh.GCV_GRID, device="cpu",
                             lambda_guard="n5b")
    for mem in (off, on):
        mem.add_task(Z_fit, y_fit, 4)
    lam0, W0, d0 = off.solve()
    lam1, W1, d1 = on.solve()

    # the defect is reproduced on the unguarded route: sticky dup evidence
    # switches the n <= d task to the x9-stable difference form, whose
    # RSS_0 is fp32 round-off, and the argmin lands on the grid edge
    assert off.rank_deficient_evidence is True and off.dup_rows == [1]
    assert d0["rss0_mode"] == "x9-stable" and d0["rss0"] is None
    assert d0["lambda_idx"] == 0 and lam0 == float(xh.GCV_GRID[0])
    assert d0["rss"] / n < 1e-5
    for key in GUARD_KEYS:
        assert key not in d0, key

    # the guard moves the pick to an admissible interior point
    assert d1["guard_band"] is True and d1["guard_bound"] is True
    assert d1["guard_fallback"] is False
    assert d1["guard_lambda_idx_orig"] == 0
    assert d1["lambda_idx"] > 0
    assert lam1 == float(xh.GCV_GRID[d1["lambda_idx"]]) and lam1 != lam0
    assert d1["rss"] / n >= 1e-5
    assert not np.array_equal(W0, W1)

    # the moved pick is exactly the argmin over the admissible grid points
    S, U = n5p.eigh_primal(on.dense_gram(np.float64))
    S = np.clip(S, 0.0, None)
    B = U.T @ np.ascontiguousarray(on.C[:, :4])
    curves = n5p.gcv_curves_primal(
        S, B, n, xh.GCV_GRID,
        rank_deficient_evidence=bool(on.rank_deficient_evidence))
    adm = (curves["rss"] / n) >= n5p.GUARD_RSS_RATIO
    assert int((~adm).sum()) == d1["n_inadmissible"]
    assert bool(adm[d1["lambda_idx"]])              # admissible choice
    assert d1["lambda_idx"] == int(np.argmin(np.where(~adm, np.inf,
                                                    curves["gcv"])))


def test_lambda_guard_out_of_band_leaves_run_bit_identical():
    """Guard on but n/d outside the band: identical lambda, weights, record."""
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    off = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, device="cpu")
    on = n5p.PrimalLiftRidge(IN_DIM, n_classes, M, SEED, device="cpu",
                             lambda_guard="n5b")
    for t in range(TASKS_N):
        rows = _task_rows(t)
        n_seen = (t + 1) * PER_TASK
        off.add_task(Z_fit[rows], y_fit[rows], n_seen)
        on.add_task(Z_fit[rows], y_fit[rows], n_seen)
        lam0, W0, d0 = off.solve()
        lam1, W1, d1 = on.solve()
        assert not (n5p.GUARD_BAND[0] <= on.n_samples / on.d
                    <= n5p.GUARD_BAND[1])          # n/d = 2.88 .. 8.64
        assert lam1 == lam0
        np.testing.assert_array_equal(W1, W0)
        assert d1["guard_band"] is False and d1["guard_bound"] is False
        assert d1["guard_fallback"] is False
        assert d1["n_inadmissible"] == 0
        assert d1["guard_lambda_idx_orig"] == d1["lambda_idx"]
        # the guard-off record is the same dict without the guard fields
        strip = {key: val for key, val in d1.items()
                 if not key.startswith("guard") and key != "n_inadmissible"}
        assert strip == d0
    # below the band (n/d = 8/25 = 0.32): also no effect, identity path
    Zs, ys, _zt, _yt, _nc = _toy(n_fit=4, n_tst=4)
    rows = _task_rows(0, n_fit=4)
    small_off = n5p.PrimalLiftRidge(IN_DIM, 6, M, SEED, device="cpu")
    small_on = n5p.PrimalLiftRidge(IN_DIM, 6, M, SEED, device="cpu",
                                  lambda_guard="n5b")
    small_off.add_task(Zs[rows], ys[rows], 2)
    small_on.add_task(Zs[rows], ys[rows], 2)
    l0, _W0s, s0 = small_off.solve()
    l1, _W1s, s1 = small_on.solve()
    assert 8 / (M + 1) < n5p.GUARD_BAND[0]
    assert l1 == l0 and s1["guard_band"] is False and s1["n_inadmissible"] == 0
    assert s0["rss0_mode"] == s1["rss0_mode"] == "zero-identity"


def test_lambda_guard_all_inadmissible_fallback_recorded(monkeypatch):
    """No admissible point: solve() keeps the unguarded pick and logs it.

    A real one-hot state can never make every grid point inadmissible (the
    top-of-grid residual is ||Y||-scale), so this safety branch of the
    pre-registered rule is exercised on injected curves at an in-band state.
    """
    Z_fit, y_fit = _guard_edge_state()        # n/d = 0.830, in band
    mem = n5p.PrimalLiftRidge(240, 4, 240, 3, grid=xh.GCV_GRID, device="cpu",
                              lambda_guard="n5b")
    mem.add_task(Z_fit, y_fit, 4)
    k = int(xh.GCV_GRID.size)

    def fake_curves(_S, _B, _n, grid, rank_deficient_evidence=False):
        gcv = np.linspace(1.0, 3.0, k)
        gcv[9] = 0.25                          # the unguarded minimum
        return {"gcv": gcv, "df": np.full(k, 5.0),
                "rss": np.full(k, 1e-12),      # every point round-off level
                "rss0_mode": "x9-stable", "rss0_reason": "synthetic"}

    monkeypatch.setattr(n5p, "gcv_curves_primal", fake_curves)
    lam, _W, diag = mem.solve()
    assert diag["guard_band"] is True and diag["guard_fallback"] is True
    assert diag["guard_bound"] is False
    assert diag["n_inadmissible"] == k
    assert diag["guard_lambda_idx_orig"] == 9 and diag["lambda_idx"] == 9
    assert lam == float(xh.GCV_GRID[9])


def test_cli_lambda_guard_recorded_and_gated(monkeypatch, tmp_path):
    """--lambda-guard plumbing: default none keeps the record unchanged,
    n5b is recorded per run and per task, is_done gates on it."""
    from src import n5_run

    assert n5_run.LAMBDA_GUARDS == ("none", "n5b")
    assert n5_run.LAMBDA_GUARD == "none"
    _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path), "--m", "16"])
    assert rc == 0
    rec = json.loads((tmp_path / "har_o0_s0_dry" / "metrics.json").read_text())
    assert "lambda_guard" not in rec              # guard off: record as before
    assert all("guard_band" not in d for d in rec["gcv_diags"])

    tmp2 = tmp_path / "n5b"
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp2), "--m", "16",
                      "--lambda-guard", "n5b"])
    assert rc == 0
    rec2 = json.loads((tmp2 / "har_o0_s0_dry" / "metrics.json").read_text())
    assert rec2["lambda_guard"] == "n5b"
    for d in rec2["gcv_diags"]:
        assert set(GUARD_KEYS) <= set(d)
        assert d["guard_band"] is False and d["guard_bound"] is False
    # the dry toy is out of band at both tasks: identical numerics
    assert rec2["lambdas"] == rec["lambdas"]

    # invalid choice is refused by the CLI
    with pytest.raises(SystemExit):
        n5_run.main(["--dry-run", "--lambda-guard", "n5c"])

    # the pre-registered sweep grid never carries the guard
    jobs = n5_run.prereg_grid(base_out_dir=tmp_path / "g", g_input="n4")
    assert all("lambda_guard" not in j for j in jobs)

    # is_done gates on lambda_guard (absence reads as "none" both ways)
    base = {"dataset": "har", "order": 0, "seed": 0, "m": 16,
            "solver": "primal", "g_input": "AB", "rules": ["R3"],
            "dry": True}
    job_n5b = dict(base, out_dir=str(tmp2), lambda_guard="n5b")
    assert n5_run.is_done(job_n5b)                 # np.True_ when done
    assert not n5_run.is_done(dict(base, out_dir=str(tmp_path),
                                  lambda_guard="n5b"))
    assert not n5_run.is_done(dict(base, out_dir=str(tmp2)))
    assert n5_run.is_done(dict(base, out_dir=str(tmp_path)))

    # JSON job lists validate the guard key
    p = tmp_path / "jobs.json"
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16,
         "lambda_guard": "n5b"},
        {"dataset": "uwave", "order": 1, "seed": 2, "m": 16}]}))
    jobs = n5_run.read_job_list(p)
    assert jobs[0]["lambda_guard"] == "n5b"
    assert "lambda_guard" not in jobs[1]
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16,
         "lambda_guard": "n5c"}]}))
    with pytest.raises(AssertionError):
        n5_run.read_job_list(p)
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16, "solver": "dual",
         "lambda_guard": "n5b"}]}))
    with pytest.raises(AssertionError):
        n5_run.read_job_list(p)


def test_dual_solver_refuses_n5b_guard():
    """The guard is primal-route only; dual + n5b fails before any work."""
    from src import n5_run

    job = {"dataset": "har", "order": 0, "seed": 0, "m": 16,
           "solver": "dual", "g_input": "AB", "rules": ["R3"], "dry": True,
           "out_dir": "/tmp/opencode/unused_n5b", "lambda_guard": "n5b"}
    with pytest.raises(AssertionError, match="primal route only"):
        n5_run.run_job(job, verbose=False)


def test_spawn_log_pid_names_include_lambda_guard(monkeypatch, tmp_path):
    """Jobs differing only in the guard never share a log or pid file."""
    from src import n5_run

    class _FakeProc:
        pid = 4242

        def poll(self):
            return 0

    monkeypatch.setattr(n5_run.subprocess, "Popen", lambda *a, **k: _FakeProc())
    monkeypatch.setattr(n5_run, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(n5_run, "PID_DIR", tmp_path / "pids")
    names = set()
    for lg in ("none", "n5b"):
        job = {"dataset": "har", "order": 0, "seed": 0, "m": 400,
               "solver": "primal", "g_input": "n4", "rules": ["R3"],
               "dry": True, "lambda_guard": lg}
        rec = n5_run._spawn(job, gpu_uuid=None, verbose=False)
        suffix = "" if lg == "none" else f"_lg{lg}"
        assert rec["log"].name == \
            f"n5_har_o0_s0_dry_m400_primal_gn4{suffix}.log"
        assert rec["pidfile"].name == \
            f"n5_har_o0_s0_dry_m400_primal_gn4{suffix}.pid"
        names.add(rec["log"].name)
        n5_run._close(rec)
    assert len(names) == 2
