"""Testes da seleção automática de blocos."""

import pytest

from tlsel.results import load_json, selection_json_path
from tlsel.selection import rank_stages, run_selection, select_technique
from tlsel.techniques import STAGES, technique_to_stages


def test_select_technique_from_scores():
    scores = {"layer1": 0.3, "layer2": 0.1, "layer3": 0.2, "layer4": 0.4}
    ranking, technique = select_technique(scores, 2)
    assert ranking == ["layer4", "layer1", "layer3", "layer2"]
    assert technique == "stages_14"


def test_rank_ties_keep_stage_order():
    assert rank_stages({"layer1": 1.0, "layer2": 1.0, "layer3": 0.5, "layer4": 1.0}) == [
        "layer1", "layer2", "layer4", "layer3"]


@pytest.mark.parametrize("variant", ["warmup", "random_head"])
def test_run_selection_on_fake(small_cfg, tmp_path, variant):
    rec = run_selection(small_cfg, dataset="fake", scenario="tiny", seed=0, variant=variant,
                        smoke=True, device="cpu", results_root=tmp_path, log=lambda *_: None)
    assert set(rec["scores"]) == set(STAGES)
    assert all(v > 0 for v in rec["scores"].values())
    assert sorted(rec["ranking"]) == sorted(STAGES)
    assert set(technique_to_stages(rec["selected_technique"])) == set(rec["ranking"][:2])
    path = selection_json_path(tmp_path, "fake", "tiny", variant, 0)
    assert load_json(path) == rec


def test_selection_deterministic(small_cfg, tmp_path):
    kwargs = dict(dataset="fake", scenario="tiny", seed=1, variant="warmup", smoke=True,
                  device="cpu", log=lambda *_: None)
    a = run_selection(small_cfg, results_root=tmp_path / "a", **kwargs)
    b = run_selection(small_cfg, results_root=tmp_path / "b", **kwargs)
    assert a["scores"] == pytest.approx(b["scores"], rel=1e-6)
    assert a["selected_technique"] == b["selected_technique"]
