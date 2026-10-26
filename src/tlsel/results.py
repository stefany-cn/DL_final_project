"""Caminhos, gravação atômica, leitura e verificação do formato dos resultados.

Cada execução grava os próprios arquivos. O JSON é sempre gravado por último e de forma
atômica (arquivo temporário + renomeação): se ele existe, a execução terminou.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

RUN_FIELDS = (
    "owner", "dataset", "scenario", "technique", "trainable_modules", "seed", "lr",
    "lpft_lp_lr", "lpft_lp_epochs", "optimizer", "batch_size", "max_epochs", "epochs_run",
    "best_epoch", "val_acc", "val_f1_macro", "test_acc", "test_f1_macro",
    "n_trainable_params", "n_total_params", "train_time_s", "n_train", "n_val", "n_test",
    "device", "torch_version", "torchvision_version", "git_commit", "config_hash", "timestamp",
)

SELECTION_FIELDS = (
    "dataset", "scenario", "seed", "variant", "scores", "ranking", "selected_technique",
    "warmup_epochs", "warmup_lr", "n_batches", "git_commit", "timestamp",
)

PRED_ARRAYS = ("y_true", "y_pred", "probs")


# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

def format_lr(lr: float) -> str:
    """Formato do LR nos nomes de arquivo, por exemplo 0.001 -> "0.001", 1e-05 -> "1e-05"."""
    return f"{float(lr):g}"


def run_json_path(root: Path, dataset: str, scenario: str, technique: str, seed: int) -> Path:
    return Path(root) / "runs" / dataset / scenario / technique / f"seed{seed}.json"


def run_preds_path(root: Path, dataset: str, scenario: str, technique: str, seed: int) -> Path:
    return Path(root) / "runs" / dataset / scenario / technique / f"seed{seed}_preds.npz"


def lr_search_json_path(root: Path, dataset: str, technique: str, lr: float,
                        stage: str = "lr") -> Path:
    """Caminho de um resultado da busca de LR.

    ``stage`` é "lr" (LR principal; no lpft, o da fase 2) ou "lp_lr" (etapa 1 do lpft,
    que escolhe o LR da fase 1). Os arquivos ficam como lr<valor>.json e lp_lr<valor>.json.
    """
    if stage not in ("lr", "lp_lr"):
        raise ValueError(f"Etapa da busca de LR desconhecida: {stage}")
    return Path(root) / "lr_search" / dataset / technique / f"{stage}{format_lr(lr)}.json"


def selection_json_path(root: Path, dataset: str, scenario: str, variant: str, seed: int) -> Path:
    return Path(root) / "selection" / dataset / scenario / variant / f"seed{seed}.json"


# ---------------------------------------------------------------------------
# Gravação atômica
# ---------------------------------------------------------------------------

def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def atomic_write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_predictions(path: Path, y_true, y_pred, probs) -> None:
    """Grava as predições do teste. As probabilidades vão em float16 para o arquivo ficar pequeno."""
    atomic_save_npz(
        path,
        y_true=np.asarray(y_true, dtype=np.int16),
        y_pred=np.asarray(y_pred, dtype=np.int16),
        probs=np.asarray(probs, dtype=np.float16),
    )


# ---------------------------------------------------------------------------
# Leitura e verificação
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_predictions(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in PRED_ARRAYS}


def _missing(record: dict, fields) -> list[str]:
    return [f for f in fields if f not in record]


def validate_run_record(record: dict) -> None:
    missing = _missing(record, RUN_FIELDS)
    if missing:
        raise ValueError(f"Campos ausentes no resultado: {missing}")


def validate_selection_record(record: dict) -> None:
    missing = _missing(record, SELECTION_FIELDS)
    if missing:
        raise ValueError(f"Campos ausentes na seleção: {missing}")
    stages = set(record["scores"])
    if set(record["ranking"]) != stages:
        raise ValueError("O ranking não contém exatamente os estágios dos escores.")


def iter_records(root: Path, kind: str):
    """Percorre os JSON de um tipo ("runs", "lr_search" ou "selection") em ordem de caminho."""
    base = Path(root) / kind
    if not base.exists():
        return
    for path in sorted(base.rglob("*.json")):
        yield path, load_json(path)
