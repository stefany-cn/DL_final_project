"""Testes do formato dos resultados, da retomada e do plano de execuções."""

from collections import Counter

import numpy as np
import pytest

import tlsel.config as C
import tlsel.runner as runner
from tlsel.cli.lr_search import choose_best_lr
from tlsel.planning import build_plan
from tlsel.results import (
    RUN_FIELDS, atomic_write_json, load_json, load_predictions, lr_search_json_path,
    run_json_path, run_preds_path,
)

QUIET = dict(log=lambda *_: None)


def _run(cfg, owners, root, technique="lp", **kw):
    return runner.execute_run(cfg, owners, kind="train", dataset="fake", scenario="tiny",
                              technique=technique, seed=0, lr=0.01, smoke=True, device="cpu",
                              results_root=root, **QUIET, **kw)


def test_run_json_has_all_fields(small_cfg, owners, tmp_path):
    rec = _run(small_cfg, owners, tmp_path)
    path = run_json_path(tmp_path, "fake", "tiny", "lp", 0)
    saved = load_json(path)
    assert saved == rec
    assert set(RUN_FIELDS) <= set(saved)
    assert saved["owner"] == "A" and saved["lpft_lp_lr"] is None
    preds = load_predictions(run_preds_path(tmp_path, "fake", "tiny", "lp", 0))
    assert len(preds["y_true"]) == len(preds["y_pred"]) == saved["n_test"]
    assert preds["probs"].shape == (saved["n_test"], 4)
    assert np.allclose(preds["probs"].astype(np.float32).sum(axis=1), 1, atol=1e-2)


def test_lpft_records_phase1(small_cfg, owners, tmp_path):
    rec = _run(small_cfg, owners, tmp_path, technique="lpft")
    assert rec["lpft_lp_lr"] == small_cfg["lpft"]["lp_lr"]
    assert rec["lpft_lp_epochs"] == 1  # limitado pelo smoke
    assert rec["n_trainable_params"] == rec["n_total_params"]


def test_resume_skips_completed(small_cfg, owners, tmp_path, monkeypatch):
    first = _run(small_cfg, owners, tmp_path)

    def fail(*a, **k):
        raise AssertionError("não deveria treinar de novo")

    monkeypatch.setattr(runner, "build_splits", fail)
    assert _run(small_cfg, owners, tmp_path) == first
    with pytest.raises(AssertionError):
        _run(small_cfg, owners, tmp_path, force=True)


def test_interrupted_run_leaves_no_json(small_cfg, owners, tmp_path, monkeypatch):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "fit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(small_cfg, owners, tmp_path)
    assert not run_json_path(tmp_path, "fake", "tiny", "lp", 0).exists()
    assert not run_preds_path(tmp_path, "fake", "tiny", "lp", 0).exists()


def test_atomic_write_failure_leaves_nothing(tmp_path):
    path = tmp_path / "x" / "seed0.json"
    with pytest.raises(TypeError):
        atomic_write_json(path, {"bad": object()})
    assert not path.exists()
    assert list(path.parent.iterdir()) == []


def test_missing_lr_fails_clearly(small_cfg, owners, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LR_DIR", tmp_path / "lr")
    with pytest.raises(C.MissingLRError, match="lr_search"):
        runner.execute_run(small_cfg, owners, kind="train", dataset="fake", scenario="tiny",
                           technique="ft", seed=0, device="cpu", results_root=tmp_path, **QUIET)


def test_lr_file_roundtrip(tmp_path):
    C.save_lr("ft", "bloodmnist", 0.001, tmp_path)
    C.save_lr("ft", "flowers102", 0.01, tmp_path)
    assert C.load_lr("ft", "bloodmnist", tmp_path) == 0.001
    assert C.load_lr("ft", "flowers102", tmp_path) == 0.01


def test_choose_best_lr(tmp_path):
    grid = [1e-4, 1e-3, 1e-2]
    for lr, f1 in zip(grid, [0.5, 0.7, 0.6]):
        atomic_write_json(lr_search_json_path(tmp_path, "fake", "ft", lr), {"val_f1_macro": f1})
    assert choose_best_lr(tmp_path, "fake", "ft", grid) == (1e-3, 0.7)


def test_plan_counts(owners, tmp_path):
    rows = build_plan(C.load_config(), owners, tmp_path)
    kinds = Counter(r["kind"] for r in rows)
    assert len(rows) == 276
    assert kinds == {"train": 180, "lr_search": 60, "selection": 36}
    assert all(r["status"] == "pending" for r in rows)
    assert {r["owner"] for r in rows if r["kind"] == "selection"} == {"C"}
