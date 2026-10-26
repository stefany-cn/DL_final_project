"""Funções auxiliares: seeds, dispositivo, commit do git, hash de configuração e horário."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from datetime import datetime

import numpy as np
import torch

from tlsel.config import REPO_ROOT


def set_seed(seed: int) -> None:
    """Fixa as seeds de random, numpy e torch (CPU e CUDA) e deixa o cuDNN determinístico.

    Observação: mesmo assim, o determinismo total em GPU não é garantido.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """worker_init_fn dos DataLoaders: deriva as seeds de cada worker da seed do torch."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def resolve_device(device: str | None = None) -> torch.device:
    """Usa o dispositivo pedido ou detecta automaticamente (cuda se disponível)."""
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str:
    """Hash curto do commit atual, ou "unknown" fora de um repositório git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def config_hash(cfg: dict) -> str:
    """Hash estável (12 caracteres) de um dicionário de configuração."""
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def timestamp() -> str:
    """Horário local em ISO 8601 com fuso, por exemplo 2026-11-06T14:00:00-03:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
