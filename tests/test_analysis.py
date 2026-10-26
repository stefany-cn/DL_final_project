"""Todos os scripts de analysis/ rodam sem erro sobre resultados fictícios."""

import numpy as np
import pandas as pd
import pytest

from analysis import aggregate, errors, make_fake_results, p2_metrics, plots, stats

FIGURES = ["fig1_f1_vs_data", "fig2_f1_vs_params", "fig3_seed_std", "fig4_selection_scores",
           "fig5_stage_combinations", "errors_cm_flowers102_k5", "errors_cm_bloodmnist_frac10"]


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("results_fake")
    assert make_fake_results.main(["--out", str(root)]) == 0
    return root


def test_aggregate(fake_root):
    assert aggregate.main(["--results-root", str(fake_root)]) == 0
    summary = pd.read_csv(fake_root / "summary.csv")
    assert len(summary) == 180
    completeness = pd.read_csv(fake_root / "completeness.csv")
    assert (completeness["status"] == "done").all()


def test_stats(fake_root):
    assert stats.main(["--results-root", str(fake_root)]) == 0
    tables = fake_root / "tables"
    for name in ("summary_stats.csv", "summary_stats.tex", "wilcoxon.csv", "wilcoxon.tex", "h2_std.csv"):
        assert (tables / name).exists()
    assert "\\toprule" in (tables / "summary_stats.tex").read_text(encoding="utf-8")
    wil = pd.read_csv(tables / "wilcoxon.csv")
    assert set(wil.groupby("dataset")["n_pairs"].max()) == {8, 10}
    assert (wil["p_holm"] >= wil["p_raw"]).all()


def test_p2_metrics(fake_root):
    assert p2_metrics.main(["--results-root", str(fake_root)]) == 0
    per_seed = pd.read_csv(fake_root / "tables" / "p2_per_seed.csv")
    assert len(per_seed) == 36
    assert per_seed["rank"].between(1, 6).all()
    assert (per_seed["regret"] >= 0).all()
    assert (per_seed["hit"] == (per_seed["rank"] == 1)).all()


def test_plots_and_errors(fake_root, tmp_path):
    out = tmp_path / "figures"
    assert plots.main(["--results-root", str(fake_root), "--out", str(out)]) == 0
    assert errors.main(["--results-root", str(fake_root), "--out", str(out)]) == 0
    for name in FIGURES:
        assert (out / f"{name}.pdf").exists() and (out / f"{name}.png").exists()
    pairs = pd.read_csv(fake_root / "tables" / "errors_top_confusions.csv")
    assert (pairs.groupby("dataset").size() == 5).all()


def test_analysis_on_empty_root(tmp_path):
    for module in (stats, p2_metrics):
        assert module.main(["--results-root", str(tmp_path)]) == 0
    assert plots.main(["--results-root", str(tmp_path), "--out", str(tmp_path / "f")]) == 0


def test_holm():
    adj = stats.holm([0.01, 0.04, np.nan, 0.03])
    assert adj[0] == pytest.approx(0.03)
    assert adj[3] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[2])
