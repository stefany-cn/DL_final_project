"""Configuração compartilhada dos testes: tudo em CPU, com o dataset fake e imagens pequenas."""

import copy

import pytest

from tlsel.config import load_config, load_owners


@pytest.fixture
def small_cfg():
    """Config padrão com imagens de 64 x 64 e batches pequenos, para os testes serem rápidos."""
    cfg = copy.deepcopy(load_config())
    cfg["transforms"]["image_size"] = 64
    cfg["transforms"]["resize_size"] = 72
    cfg["datasets"]["fake"]["image_size"] = 64
    cfg["training"]["batch_size"] = 8
    cfg["training"]["num_workers"] = 0
    return cfg


@pytest.fixture
def owners():
    return load_owners()
