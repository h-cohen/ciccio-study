"""Protocol-level tests: splits, task stream, and recursive == joint ridge."""

import numpy as np
import pytest

from src.features import fit_transform, make_transform, normalize_input, transform
from src.head import RecursiveRidge, add_bias, standardize_apply, standardize_fit
from src.run_n1 import parse_int_list, split_indices
from src.tscil_data import DATASETS, class_order, load_dataset, task_classes


def test_parse_int_list():
    assert parse_int_list("0-4") == [0, 1, 2, 3, 4]
    assert parse_int_list("0,2,4") == [0, 2, 4]
    assert parse_int_list("3-4,1") == [1, 3, 4]
    with pytest.raises(ValueError):
        parse_int_list(",")


def test_split_is_stratified_disjoint_and_complete():
    y = np.repeat(np.arange(4), 100)
    classes = [1, 3]
    fit, early, val = split_indices(y, classes, np.random.default_rng(0))
    for c in classes:
        n = np.count_nonzero(y[fit] == c)
        n_e = np.count_nonzero(y[early] == c)
        n_v = np.count_nonzero(y[val] == c)
        assert (n, n_e, n_v) == (80, 10, 10)
    assert not set(fit) & set(early) and not set(fit) & set(val)
    assert not set(early) & set(val)
    assert set(fit) | set(early) | set(val) == set(np.flatnonzero(np.isin(y, classes)))
    # deterministic for a given seed
    again = split_indices(y, classes, np.random.default_rng(0))
    np.testing.assert_array_equal(fit, again[0])


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_task_stream_class_counts(name):
    info = DATASETS[name]
    expected_tasks = {"har": 3, "uwave": 4, "dailysports": 9, "wisdm": 9,
                      "grabmyo": 8}
    order = class_order(name, run=0)
    tasks = task_classes(name, order, "all")
    assert len(tasks) == expected_tasks[name]
    assert all(len(t) == 2 for t in tasks)
    assert [c for t in tasks for c in t] == order
    assert sorted(c for t in tasks for c in t) == list(range(info["n_classes"]))


def test_uwave_order0_class_order():
    assert class_order("uwave", run=0) == [2, 1, 6, 0, 4, 5, 3, 7]


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_loader_shapes_and_class_counts(dataset):
    info = DATASETS[dataset]
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    assert X_tr.shape[1:] == (info["channels"], info["length"])
    assert X_te.shape[1:] == (info["channels"], info["length"])
    assert X_tr.dtype == np.float32 and X_te.dtype == np.float32
    assert sorted(np.unique(y_tr)) == list(range(info["n_classes"]))
    assert sorted(np.unique(y_te)) == list(range(info["n_classes"]))
    assert len(y_tr) == len(X_tr) and len(y_te) == len(X_te)


def test_recursive_ridge_equals_joint_ridge_uwave():
    """Spec test 1: one dataset (uwave), one order, recursive == joint solve."""
    X_tr, y_tr, X_te, _ = load_dataset("uwave")
    order = class_order("uwave", run=0)
    tasks = task_classes("uwave", order, "all")
    X_tr = normalize_input(X_tr, "uwave")
    X_te = normalize_input(X_te, "uwave")
    splits = [split_indices(y_tr, c, np.random.default_rng(0)) for c in tasks]
    pos = {c: i for i, c in enumerate(order)}

    tr = make_transform("C1", seed=0, n_kernels=500)
    fit_transform(tr, X_tr[splits[0][0]])
    head = None
    phis, labels_all = [], []
    for t, classes in enumerate(tasks):
        Phi = transform(tr, X_tr[splits[t][0]])
        if t == 0:
            mean, std = standardize_fit(Phi)
            head = RecursiveRidge(Phi.shape[1] + 1, len(order))
        Phi = add_bias(standardize_apply(Phi, mean, std))
        labels = np.array([pos[c] for c in y_tr[splits[t][0]]])
        head.update(Phi, labels, n_seen_after=2 * (t + 1))
        phis.append(Phi)
        labels_all.append(labels)

    Phi_all = np.vstack(phis)
    Y_all = np.eye(len(order))[np.concatenate(labels_all)]
    lam = 0.1
    W_joint = np.linalg.solve(Phi_all.T @ Phi_all + lam * np.eye(head.d),
                              Phi_all.T @ Y_all)
    W_rec = head.solve(lam)
    rel = np.linalg.norm(W_rec - W_joint) / np.linalg.norm(W_joint)
    assert rel < 1e-6, rel

    Phi_te = add_bias(standardize_apply(transform(tr, X_te), mean, std))
    np.testing.assert_array_equal(head.predict(Phi_te, W_rec),
                                  np.argmax(Phi_te @ W_joint, axis=1))
