"""N9: block-diagonal ridge ensemble (seeds, averaging, state, plumbing).

Fast tests only: the problems are the toy lift and the synthetic pipeline of
``tests/test_n5.py`` (no dataset is loaded, no MiniRocket is fitted), so the
whole file stays in seconds.  It covers the four requirements of the
implementation task plus the pilot plumbing:

* ``blocks = 1`` is the unchanged single-lift path (a B = 1 wrapper is its
  single member bit for bit; the default record carries no new keys and is
  identical to an explicit ``--blocks 1`` record);
* ``B = 2`` equals the average of two independent single-block runs that
  lift with the derived seeds -- scores per task, per-block lambdas and the
  full per-task GCV records, bit for bit;
* the retained-state accounting is the sum over blocks (packed Grams,
  C matrices, per-block counts, shared standardiser / MiniRocket once);
* no past rows survive a task in any block, and the members keep only the
  packed triangle (never a dense ``(m+1)^2`` block);
* the pilot grids -- src's reviewed 20-job ``--gen-n9-grid`` and the
  launcher's D35 30-job repin (B=4 m=7500, B=3 m=9000, B=2 m=11000) -- the
  ``--blocks`` CLI plumbing (is_done gating, log/pid names, dual-solver
  refusal) and the launcher's ``--dry-run``.
"""

import json
import os
import pathlib
import subprocess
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
M_BLOCK = 24
SEED = 7
GUARD_KEYS = ("guard_band", "guard_bound", "guard_fallback",
              "n_inadmissible", "guard_lambda_idx_orig")


# --------------------------------------------------------------------------- #
# toy data / helpers (as tests/test_n5.py)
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
    lo = t * per_task * n_fit
    return np.arange(lo, lo + per_task * n_fit)


def _row_buffers(obj, n_rows: int) -> list[str]:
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


def _feats(n_classes=6, per_task=2, n_fit=12, n_tst=8, in_dim=6, seed=3):
    """Synthetic F2 blocks in the shape of ``x26_br.features``."""
    rng = np.random.default_rng(seed)
    y_tr = np.concatenate([np.full(n_fit, c) for c in range(n_classes)])
    y_te = np.concatenate([np.full(n_tst, c) for c in range(n_classes)])
    n_tasks = n_classes // per_task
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
    return {"Z_fit": rng.standard_normal(
                (y_tr.size, in_dim)).astype(np.float32),
            "Z_tst": rng.standard_normal(
                (y_te.size, in_dim)).astype(np.float32),
            "Z_val": None, "sp": sp,
            "params": types.SimpleNamespace(biases=np.zeros(8, np.float32),
                                            dilations=np.zeros(2, np.int64)),
            "mean": np.zeros(in_dim), "std": np.ones(in_dim),
            "y_tr": y_tr, "y_te": y_te,
            "n_train_rows": int(y_tr.size), "sec_feat": 0.0,
            "cache_hit": False, "cache_dir": ""}


def _patch_pipeline(monkeypatch):
    """Replace the F2 feature build and branch G with synthetic blocks."""
    from src import n5_ginput, x26_br, x26_rules

    feats = _feats()
    sp, y_tr, y_te = feats["sp"], feats["y_tr"], feats["y_te"]
    calls = {"bg": []}

    def fake_features(dataset, order, seed, n_kernels, cache_root, device,
                      batch=64, val_rows=None, verbose=True):
        rng = np.random.default_rng(3)
        return {"Z_fit": rng.standard_normal((y_tr.size, 6)).astype(np.float32),
                "Z_tst": rng.standard_normal((y_te.size, 6)).astype(np.float32),
                "Z_val": None, "sp": sp,
                "params": types.SimpleNamespace(
                    biases=np.zeros(8, np.float32),
                    dilations=np.zeros(2, np.int64)),
                "mean": np.zeros(6), "std": np.ones(6),
                "y_tr": y_tr, "y_te": y_te,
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
        raise AssertionError("N5/N9 must not select w on VAL (fixed 0.75)")

    monkeypatch.setattr(x26_br, "features", fake_features)
    monkeypatch.setattr(n5_ginput, "run_bg", fake_branch_g)
    monkeypatch.setattr(x26_rules, "select_weight", _no_selection)
    monkeypatch.setattr(x26_rules, "select_branch", _no_selection)
    return calls


# --------------------------------------------------------------------------- #
# seed derivation
# --------------------------------------------------------------------------- #
def test_block_seeds_derivation():
    """B=1 keeps the run seed; B>=2 spawns distinct deterministic children."""
    assert n5p.block_seeds(SEED, 1) == [SEED]
    for blocks in (2, 4, 8):
        seeds = n5p.block_seeds(SEED, blocks)
        assert len(seeds) == blocks
        assert len(set(seeds)) == blocks                 # distinct
        assert seeds == n5p.block_seeds(SEED, blocks)    # deterministic
        assert all(isinstance(s, int) and s >= 0 for s in seeds)
    assert n5p.block_seeds(0, 4) != n5p.block_seeds(1, 4)  # run-seed derived
    with pytest.raises(AssertionError):
        n5p.block_seeds(SEED, 0)


# --------------------------------------------------------------------------- #
# B = 1 is the unchanged single lift
# --------------------------------------------------------------------------- #
def test_blocks1_member_is_the_plain_primal_bit_for_bit():
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    ens = n5p.BlockPrimalRidge(IN_DIM, n_classes, M_BLOCK, SEED, blocks=1,
                               grid=xh.GCV_GRID, device="cpu")
    plain = n5p.PrimalLiftRidge(IN_DIM, n_classes, M_BLOCK, SEED,
                                grid=xh.GCV_GRID, device="cpu")
    assert ens.seeds == [SEED] and len(ens.members) == 1
    for t in range(TASKS_N):
        rows = _task_rows(t)
        n_seen = (t + 1) * PER_TASK
        ens.add_task(Z_fit[rows], y_fit[rows], n_seen)
        plain.add_task(Z_fit[rows], y_fit[rows], n_seen)
        np.testing.assert_array_equal(ens.members[0].G, plain.G)
        np.testing.assert_array_equal(ens.members[0].C, plain.C)
        lam_e, W_e, d_e = ens.solve()[0]
        lam_p, W_p, d_p = plain.solve()
        assert lam_e == lam_p
        np.testing.assert_array_equal(W_e, W_p)
        assert d_e == d_p
        assert _row_buffers(ens, int(y_fit.size)) == []
    assert ens.state_bytes() == plain.state_bytes()
    assert ens.state_mib() == plain.state_mib()
    assert ens.state_mib_dense() == plain.state_mib_dense()


# --------------------------------------------------------------------------- #
# B = 2 equals the average of two single-block runs (the N9 requirement)
# --------------------------------------------------------------------------- #
def test_blocks2_equals_average_of_two_single_block_runs():
    seeds = n5p.block_seeds(SEED, 2)
    # the ensemble erases its own rows (production default) while the two
    # reference runs keep theirs, so the erase ordering is covered too; the
    # PREREG_N5b guard is on for all three (the pilot configuration)
    rb = n5p.run_br_blocks(_feats(), "toy", 0, SEED, m=M_BLOCK, blocks=2,
                           device="cpu", erase_past_rows=True,
                           lambda_guard="n5b")
    r0 = n5p.run_br_primal(_feats(), "toy", 0, seeds[0], m=M_BLOCK,
                           device="cpu", erase_past_rows=False,
                           lambda_guard="n5b")
    r1 = n5p.run_br_primal(_feats(), "toy", 0, seeds[1], m=M_BLOCK,
                           device="cpu", erase_past_rows=False,
                           lambda_guard="n5b")
    T = len(rb["scores"])
    assert T == len(r0["scores"]) == len(r1["scores"])
    for t in range(T):
        np.testing.assert_array_equal(
            rb["scores"][t], (r0["scores"][t] + r1["scores"][t]) / 2)
    assert rb["blocks"] == 2 and rb["m"] == M_BLOCK
    assert rb["m_total"] == 2 * M_BLOCK
    assert rb["block_seeds"] == seeds
    assert rb["block_lambdas"][0] == r0["lambdas"]
    assert rb["block_lambdas"][1] == r1["lambdas"]
    assert rb["lambdas"] == [[r0["lambdas"][t], r1["lambdas"][t]]
                             for t in range(T)]
    assert rb["gcv_diags"][0] == r0["gcv_diags"]
    assert rb["gcv_diags"][1] == r1["gcv_diags"]
    assert rb["rss0_modes"] == [d["rss0_mode"] for d in r0["gcv_diags"]]
    assert rb["dup_rows"] == [d["dup_rows_in_task"] for d in r0["gcv_diags"]]
    assert rb["rank_deficient_evidence"] == \
        r0["rank_deficient_evidence"] == r1["rank_deficient_evidence"]
    assert rb["seen_steps"] == r0["seen_steps"] == r1["seen_steps"]
    assert rb["tau"] > 0.0 and np.isfinite(rb["tau"])
    # the guard fields are per block per task; the band follows n/d_b per
    # task (the toy's first task sits inside the band, the rest outside)
    for block in rb["gcv_diags"]:
        for d in block:
            assert set(GUARD_KEYS) <= set(d)
            assert d["guard_band"] == bool(
                n5p.GUARD_BAND[0] <= d["n"] / (M_BLOCK + 1)
                <= n5p.GUARD_BAND[1])
    # seen_steps / scores shape exactly as the single-block run's
    for t in range(T):
        assert rb["scores"][t].shape == r0["scores"][t].shape


def test_run_br_blocks_refuses_blocks1():
    with pytest.raises(AssertionError, match="blocks == 1"):
        n5p.run_br_blocks(_feats(), "toy", 0, SEED, m=M_BLOCK, blocks=1,
                          device="cpu")


# --------------------------------------------------------------------------- #
# state accounting = the sum over blocks
# --------------------------------------------------------------------------- #
def test_state_accounting_is_the_sum_of_blocks():
    feats = _feats()
    seeds = n5p.block_seeds(SEED, 2)
    rb = n5p.run_br_blocks(feats, "toy", 0, SEED, m=M_BLOCK, blocks=2,
                           device="cpu", erase_past_rows=True)
    r0 = n5p.run_br_primal(_feats(), "toy", 0, seeds[0], m=M_BLOCK,
                           device="cpu", erase_past_rows=False)
    r1 = n5p.run_br_primal(_feats(), "toy", 0, seeds[1], m=M_BLOCK,
                           device="cpu", erase_past_rows=False)
    assert rb["state_bytes"] == r0["state_bytes"] + r1["state_bytes"]
    assert rb["retained_mib"] == pytest.approx(
        r0["retained_mib"] + r1["retained_mib"])
    assert rb["block_mib"] == [r0["retained_mib"], r1["retained_mib"]]

    mem = rb["memory"]
    d = M_BLOCK + 1
    n_classes = int(rb["n_classes"])
    d_raw = int(rb["d_raw"])
    packed = d * (d + 1) // 2 * 4
    assert mem["blocks"] == 2 and mem["m"] == M_BLOCK
    assert mem["m_total"] == 2 * M_BLOCK
    assert mem["gram_storage"] == n5p.GRAM_STORAGE
    assert mem["mib_G"] == pytest.approx(2 * packed / 2 ** 20)
    assert mem["mib_C"] == pytest.approx(2 * d * n_classes * 8 / 2 ** 20)
    assert mem["mib_labels_counts"] == pytest.approx(
        (2 * n_classes * 8 + n_classes * n_classes * 8) / 2 ** 20)
    assert mem["mib_standardizer"] == pytest.approx(2 * d_raw * 8 / 2 ** 20)
    mini = n5p.mib(n5p.params_nbytes(feats["params"]))
    assert mem["mib_minirocket"] == pytest.approx(mini)
    assert mem["mib_state_R"] == pytest.approx(
        mem["mib_G"] + mem["mib_C"] + mem["mib_standardizer"]
        + mem["mib_labels_counts"] + mini)
    assert mem["mib_state_R_complete"] is True
    assert mem["mib_lift_weights"] == pytest.approx(
        d_raw * (2 * M_BLOCK) * 4 / 2 ** 20)
    assert mem["block_mib"] == [pytest.approx(
        (packed + d * n_classes * 8 + n_classes * 8) / 2 ** 20)] * 2
    assert mem["state_mib"] == mem["mib_G"]
    assert mem["state_mib_dense"] == mem["mib_G_dense"]
    # rb["state_mib_dense"] keeps PrimalLiftRidge's meaning: the per-block
    # dense Gram + C + counts, summed over blocks
    assert rb["state_mib_dense"] == pytest.approx(
        2 * (d * d * 4 + d * n_classes * 8 + n_classes * 8) / 2 ** 20)
    # the single lift at the same total width keeps the cross-block terms,
    # and its lift-weight size is the B small ones summed
    single = n5p.memory_accounting(m=2 * M_BLOCK, n_classes=n_classes,
                                   d_raw=d_raw, params=feats["params"],
                                   mean=feats["mean"], std=feats["std"],
                                   rows_retained=0, solver="primal")
    assert single["mib_G"] > mem["mib_G"]
    assert single["mib_lift_weights"] == pytest.approx(mem["mib_lift_weights"])


# --------------------------------------------------------------------------- #
# no past rows retained (per block)
# --------------------------------------------------------------------------- #
def test_no_row_buffers_survive_a_task():
    Z_fit, y_fit, _Z_tst, _y, n_classes = _toy()
    ens = n5p.BlockPrimalRidge(IN_DIM, n_classes, M_BLOCK, SEED, blocks=3,
                               grid=xh.GCV_GRID, device="cpu")
    dual = xh.MemberLiftRidge(IN_DIM, n_classes, M_BLOCK, SEED,
                              n_fit_max=int(y_fit.size), grid=xh.GCV_GRID,
                              device="cpu")
    start = 0
    for t in range(TASKS_N):
        rows = _task_rows(t)
        n_seen = (t + 1) * PER_TASK
        end = dual.lift_into(Z_fit[rows], start)
        dual.add_task(start, end, y_fit[rows], n_seen)
        ens.add_task(Z_fit[rows], y_fit[rows], n_seen)
        solved = ens.solve()
        start = end
        assert _row_buffers(ens, end) == []
        for member in ens.members:
            assert _row_buffers(member, end) == []
            # packed triangle only, never a dense (m+1)^2 block
            assert member.G.ndim == 1
            assert member.G.shape == (n5p.gram_packed_size(M_BLOCK + 1),)
            assert member.n_samples == end and member.n_seen == n_seen
        assert "phi" in _row_buffers(dual, int(y_fit.size))  # check works
        # the data guard read the same rows in every block
        assert len(set(tuple(m.dup_rows) for m in ens.members)) == 1
        assert len(solved) == 3
        for lam, W, _d in solved:
            assert lam > 0.0 and np.isfinite(W).all()


# --------------------------------------------------------------------------- #
# CLI plumbing: --blocks 2 record; default == --blocks 1 (bit-identical)
# --------------------------------------------------------------------------- #
def test_cli_blocks2_record_and_is_done(monkeypatch, tmp_path):
    from src import n5_run

    _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path / "b2"),
                      "--m", "16", "--blocks", "2",
                      "--lambda-guard", "n5b"])
    assert rc == 0
    rdir = tmp_path / "b2" / "har_o0_s0_dry"
    rec = json.loads((rdir / "metrics.json").read_text())
    assert rec["blocks"] == 2 and rec["m"] == 16
    assert rec["m_total"] == 32
    assert rec["lambda_guard"] == "n5b"
    T = int(rec["n_tasks"])
    br = rec["branches"]["B-R"]
    assert br["blocks"] == 2 and br["m_total"] == 32
    assert br["block_seeds"] == n5p.block_seeds(0, 2)
    assert len(br["block_mib"]) == 2
    assert len(br["block_lambda_idx"]) == 2
    assert all(len(b) == T for b in br["block_lambda_idx"])
    # task-major lambdas vs the block-major GCV records
    assert len(rec["gcv_diags"]) == 2 and len(rec["gcv_diags"][0]) == T
    assert rec["lambdas"] == [
        [rec["gcv_diags"][b][t]["lambda"] for b in range(2)]
        for t in range(T)]
    assert br["block_lambda_idx"] == [
        [d["lambda_idx"] for d in block] for block in rec["gcv_diags"]]
    for block in rec["gcv_diags"]:
        for d in block:
            assert set(GUARD_KEYS) <= set(d)
    mem = rec["memory"]
    d = 16 + 1
    assert mem["blocks"] == 2 and mem["m_total"] == 32
    assert mem["block_mib"] == br["block_mib"]
    assert mem["mib_G"] == pytest.approx(2 * d * (d + 1) / 2 * 4 / 2 ** 20)
    assert mem["mib_state_R_complete"] is True
    assert rec["state_mib"] == pytest.approx(mem["mib_G"])
    assert np.isfinite(rec["rules"]["R3"]["final_acc"])
    assert isinstance(rec["lambdas"][0], list)   # B entries per task
    z = np.load(rdir / "scores.npz")
    assert {k for k in z.files} == {f"{b}_t{t}" for b in ("G", "R")
                                    for t in range(T)}

    # is_done gates on blocks (absence reads as 1 on both sides)
    base = {"dataset": "har", "order": 0, "seed": 0, "m": 16,
            "solver": "primal", "g_input": "AB", "rules": ["R3"],
            "lambda_guard": "n5b", "dry": True,
            "out_dir": str(tmp_path / "b2")}
    assert n5_run.is_done(dict(base, blocks=2))
    assert not n5_run.is_done(dict(base))                      # blocks gate
    assert not n5_run.is_done(dict(base, blocks=3))
    assert not n5_run.is_done(dict(base, blocks=2, m=17))      # m gate still


def test_cli_default_and_blocks1_records_identical(monkeypatch, tmp_path):
    """Default (no --blocks) and --blocks 1 produce the same record; the
    ensemble keys appear only when B > 1."""
    from src import n5_run

    _patch_pipeline(monkeypatch)
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path / "d"),
                      "--m", "16"])
    assert rc == 0
    rc = n5_run.main(["--dry-run", "--out-dir", str(tmp_path / "b1"),
                      "--m", "16", "--blocks", "1"])
    assert rc == 0
    a = json.loads((tmp_path / "d" / "har_o0_s0_dry" / "metrics.json")
                   .read_text())
    b = json.loads((tmp_path / "b1" / "har_o0_s0_dry" / "metrics.json")
                   .read_text())
    for rec in (a, b):
        assert "blocks" not in rec and "m_total" not in rec
        br = rec["branches"]["B-R"]
        assert "blocks" not in br and "block_seeds" not in br
        assert isinstance(rec["lambdas"], list)
        assert isinstance(rec["lambdas"][0], float)   # flat, as in N5
    for key in ("m", "solver", "lambdas", "gcv_diags", "memory", "rules",
                "tau", "state_mib", "state_mib_dense"):
        assert json.dumps(a[key], sort_keys=True) == json.dumps(
            b[key], sort_keys=True), key
    za = np.load(tmp_path / "d" / "har_o0_s0_dry" / "scores.npz")
    zb = np.load(tmp_path / "b1" / "har_o0_s0_dry" / "scores.npz")
    assert set(za.files) == set(zb.files)
    for k in za.files:
        np.testing.assert_array_equal(za[k], zb[k])


def test_dual_solver_refuses_blocks():
    from src import n5_run

    job = {"dataset": "har", "order": 0, "seed": 0, "m": 16, "blocks": 2,
           "solver": "dual", "g_input": "AB", "rules": ["R3"], "dry": True,
           "out_dir": "/tmp/opencode/unused_n9", "lambda_guard": "none"}
    with pytest.raises(AssertionError, match="primal route only"):
        n5_run.run_job(job, verbose=False)


def test_read_job_list_validates_blocks(tmp_path):
    from src import n5_run

    p = tmp_path / "jobs.json"
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16, "blocks": 2},
        {"dataset": "uwave", "order": 1, "seed": 2, "m": 16}]}))
    jobs = n5_run.read_job_list(p)
    assert jobs[0]["blocks"] == 2 and "blocks" not in jobs[1]
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16, "blocks": 0}]}))
    with pytest.raises(AssertionError):
        n5_run.read_job_list(p)
    p.write_text(json.dumps({"jobs": [
        {"dataset": "har", "order": 0, "seed": 0, "m": 16, "blocks": 2,
         "solver": "dual"}]}))
    with pytest.raises(AssertionError):
        n5_run.read_job_list(p)


def test_spawn_log_pid_names_include_blocks(monkeypatch, tmp_path):
    from src import n5_run

    class _FakeProc:
        pid = 4242

        def poll(self):
            return 0

    monkeypatch.setattr(n5_run.subprocess, "Popen",
                        lambda *a, **k: _FakeProc())
    monkeypatch.setattr(n5_run, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(n5_run, "PID_DIR", tmp_path / "pids")
    names = set()
    for blocks in (1, 2):
        job = {"dataset": "har", "order": 0, "seed": 0, "m": 400,
               "solver": "primal", "g_input": "n4", "rules": ["R3"],
               "dry": True, "blocks": blocks}
        rec = n5_run._spawn(job, gpu_uuid=None, verbose=False)
        suffix = "" if blocks == 1 else "_b2"
        assert rec["log"].name == \
            f"n5_har_o0_s0_dry_m400_primal_gn4{suffix}.log"
        assert rec["pidfile"].name == \
            f"n5_har_o0_s0_dry_m400_primal_gn4{suffix}.pid"
        names.add(rec["log"].name)
        n5_run._close(rec)
    assert len(names) == 2


# --------------------------------------------------------------------------- #
# the 20-job pilot grid
# --------------------------------------------------------------------------- #
def test_pilot_grid_n9_composition_order_and_paths(tmp_path):
    from src import n5_run

    jobs = n5_run.pilot_grid_n9(base_out_dir=tmp_path)
    assert len(jobs) == 20
    keys = [(j["dataset"], j["order"], j["seed"], j["m"], j["blocks"])
            for j in jobs]
    assert len(set(keys)) == 20
    assert {(j["blocks"], j["m"]) for j in jobs} == {(4, 7_500), (8, 5_000)}
    assert {j["dataset"] for j in jobs} == {"wisdm", "grabmyo"}
    assert all(j["seed"] == 0 and 0 <= j["order"] <= 4 for j in jobs)
    assert {j["solver"] for j in jobs} == {"primal"}
    assert {j["g_input"] for j in jobs} == {"n4"}        # pinned pilot arm
    assert {j["lambda_guard"] for j in jobs} == {"n5b"}  # pinned pilot guard
    assert {tuple(j["rules"]) for j in jobs} == {("R3",)}
    for job in jobs:
        assert job["out_dir"] == str(
            tmp_path / f"b{job['blocks']}_m{job['m']}")
    # queue order: B=4 arm first, GrabMyo before WISDM, orders 0-4
    queued = n5_run._queue_order(jobs)
    assert [j["prio"] for j in queued] == list(range(20))
    assert [(j["blocks"], j["dataset"]) for j in queued[:10]] == \
        [(4, "grabmyo")] * 5 + [(4, "wisdm")] * 5
    assert [(j["blocks"], j["dataset"]) for j in queued[10:]] == \
        [(8, "grabmyo")] * 5 + [(8, "wisdm")] * 5
    # the default base is the pilot tree; the summary shows the blocks
    default = n5_run.pilot_grid_n9()
    assert {str(pathlib.Path(j["out_dir"]).parent) for j in default} == \
        {str(n5_run.N9_RESULTS_DIR)}
    assert "b=4" in n5_run.job_summary(queued[0])
    assert "b=" not in n5_run.job_summary(
        {"dataset": "har", "order": 0, "seed": 0, "m": 16})


def test_gen_n9_grid_cli(tmp_path, capsys):
    from src import n5_run

    path = tmp_path / "grid" / "jobs.json"
    rc = n5_run.main(["--gen-n9-grid", str(path), "--out-dir",
                      str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert rc == 0 and path.is_file()
    assert "20 jobs" in out
    written = json.loads(path.read_text())["jobs"]
    assert len(written) == 20
    assert written == n5_run.pilot_grid_n9(base_out_dir=tmp_path / "runs")


# --------------------------------------------------------------------------- #
# the launcher's --dry-run
# --------------------------------------------------------------------------- #
def _launcher(*args, env=None):
    root = pathlib.Path(__file__).resolve().parents[1]
    e = dict(os.environ)
    e.pop("N5_G_INPUT", None)
    e.update(env or {})
    return subprocess.run(["bash", str(root / "scripts" / "n9_launch.sh"),
                           *args], cwd=str(root), env=e, text=True,
                          capture_output=True, timeout=300)


def test_n9_launcher_dry_run_shows_30_and_first_jobs(tmp_path):
    res = _launcher("--dry-run", "--out-dir", str(tmp_path))
    assert res.returncode == 0, res.stderr + res.stdout
    assert "30 jobs" in res.stdout
    assert "nothing launched" in res.stdout
    assert res.stdout.count("b=4") >= 12
    jobs = json.loads((tmp_path / "jobs_n9_pilot.json").read_text())["jobs"]
    assert len(jobs) == 30
    # the D35 arms repinned in the launcher (user 2026-12-06): src keeps the
    # reviewed 20-job N9_ARMS and scripts/n9_launch.sh overrides them, so
    # this job list is the queue that actually runs
    assert {(j["blocks"], j["m"]) for j in jobs} == \
        {(4, 7_500), (3, 9_000), (2, 11_000)}
    assert {j["dataset"] for j in jobs} == {"wisdm", "grabmyo"}
    assert all(j["seed"] == 0 and 0 <= j["order"] <= 4 for j in jobs)
    assert {j["solver"] for j in jobs} == {"primal"}
    assert {j["g_input"] for j in jobs} == {"n4"}
    assert {j["lambda_guard"] for j in jobs} == {"n5b"}
    assert jobs[0]["out_dir"] == str(tmp_path / "b4_m7500")
    # nothing was launched: no run directory, no metrics
    assert not list(tmp_path.rglob("metrics.json"))
    assert not (tmp_path / "b4_m7500").exists()
    # the queue preview is the dispatch order (GrabMyo B=4 first)
    grab = [ln for ln in res.stdout.splitlines() if "grabmyo" in ln]
    assert len(grab) >= 5 and all("b=4" in ln for ln in grab[:5])


def test_n9_launcher_jobs_flag_overrides_job_list_path(tmp_path):
    res = _launcher("--dry-run", "--out-dir", str(tmp_path / "out"),
                    "--jobs", str(tmp_path / "alt" / "jobs.json"))
    assert res.returncode == 0, res.stderr + res.stdout
    p = tmp_path / "alt" / "jobs.json"
    assert p.is_file()
    jobs = json.loads(p.read_text())["jobs"]
    assert len(jobs) == 30
    assert jobs[0]["out_dir"] == str(tmp_path / "out" / "b4_m7500")
    assert not (tmp_path / "out").exists()   # only the list was written
