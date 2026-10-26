"""Testes do congelamento de módulos para cada técnica."""

import pytest
import torch
from torch import nn

from tlsel.models import build_model, count_parameters
from tlsel.techniques import (
    MODULE_NAMES, STAGE_TECHNIQUES, TECHNIQUES, get_technique, stages_to_technique,
    technique_to_stages,
)
from tlsel.train import make_optimizer

NUM_CLASSES = 4
# Número de parâmetros de cada módulo da ResNet-18 do torchvision.
MODULE_PARAMS = {
    "conv1": 9408, "bn1": 128, "layer1": 147968, "layer2": 525568,
    "layer3": 2099712, "layer4": 8393728, "fc": 512 * NUM_CLASSES + NUM_CLASSES,
}
EXPECTED_TRAINABLE = {
    "scratch": MODULE_NAMES, "lp": ("fc",), "ft": MODULE_NAMES, "lpft": ("fc",),  # lpft: fase 1
    "stages_12": ("layer1", "layer2", "fc"), "stages_13": ("layer1", "layer3", "fc"),
    "stages_14": ("layer1", "layer4", "fc"), "stages_23": ("layer2", "layer3", "fc"),
    "stages_24": ("layer2", "layer4", "fc"), "stages_34": ("layer3", "layer4", "fc"),
}


def _model(technique):
    torch.manual_seed(0)
    return build_model(get_technique(technique), NUM_CLASSES, use_pretrained=False)


def _module_trainable(model, name):
    flags = {p.requires_grad for p in model.stage(name).parameters()}
    assert len(flags) == 1, f"{name} tem parâmetros com requires_grad misturado"
    return flags.pop()


@pytest.mark.parametrize("technique", TECHNIQUES)
def test_trainable_modules(technique):
    model = _model(technique)
    trainable = {n for n in MODULE_NAMES if _module_trainable(model, n)}
    assert trainable == set(EXPECTED_TRAINABLE[technique])


@pytest.mark.parametrize("technique", TECHNIQUES)
def test_parameter_counts(technique):
    trainable, total = count_parameters(_model(technique))
    assert total == sum(MODULE_PARAMS.values())
    assert trainable == sum(MODULE_PARAMS[m] for m in EXPECTED_TRAINABLE[technique])


@pytest.mark.parametrize("technique", ["lp", "stages_12", "stages_34"])
def test_frozen_batchnorm_stays_in_eval(technique):
    model = _model(technique)
    model.train()
    for name in MODULE_NAMES:
        for m in model.stage(name).modules():
            if isinstance(m, nn.BatchNorm2d):
                assert m.training == (name in EXPECTED_TRAINABLE[technique])
    model.eval()
    model.train()
    assert not model.stage("bn1").training


@pytest.mark.parametrize("technique", ["lp", "stages_24", "ft"])
def test_only_trainable_weights_change(technique):
    model = _model(technique)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = make_optimizer(model, 0.1, {"optimizer": "sgd", "momentum": 0.9, "weight_decay": 1e-4})
    model.train()
    x, y = torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3])
    nn.functional.cross_entropy(model(x), y).backward()
    opt.step()
    after = model.state_dict()
    trainable = EXPECTED_TRAINABLE[technique]
    for key, value in before.items():
        module = key.split(".")[1]  # chaves no formato net.<módulo>....
        changed = not torch.equal(value, after[key])
        if module not in trainable:
            # Pesos e estatísticas da BatchNorm congelada não mudam.
            assert not changed, f"{key} mudou, mas {module} está congelado"
        elif key.endswith("weight") and "bn" not in key and "downsample.1" not in key:
            assert changed, f"{key} deveria ter mudado"


def test_optimizer_receives_only_trainable_params():
    model = _model("stages_34")
    opt = make_optimizer(model, 0.1, {"optimizer": "sgd", "momentum": 0.9, "weight_decay": 1e-4})
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == count_parameters(model)[0]


def test_lpft_phase_switch():
    tech = get_technique("lpft")
    model = _model("lpft")
    assert model.trainable_modules == ["fc"]
    model.set_trainable_modules(tech.trainable_modules)
    model.train()
    assert count_parameters(model)[0] == sum(MODULE_PARAMS.values())
    assert model.stage("bn1").training


def test_technique_ids_roundtrip():
    for t in STAGE_TECHNIQUES:
        assert stages_to_technique(technique_to_stages(t)) == t
    assert stages_to_technique(["layer4", "layer2"]) == "stages_24"
    assert get_technique("stages_123").trainable_modules == ("layer1", "layer2", "layer3", "fc")
    with pytest.raises(ValueError):
        get_technique("stages_15")
