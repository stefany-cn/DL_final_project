"""Leitura da configuração (YAML), do mapeamento de responsáveis e das variáveis de ambiente."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.yaml"
OWNERS_PATH = CONFIG_DIR / "owners.yaml"
LR_DIR = CONFIG_DIR / "lr"
PLAN_PATH = REPO_ROOT / "experiments" / "plan.csv"


class MissingLRError(RuntimeError):
    """O learning rate de uma técnica ainda não foi definido pela busca de LR."""


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path | None = None) -> dict:
    """Lê o arquivo de configuração (padrão: configs/default.yaml)."""
    return _read_yaml(Path(path) if path else DEFAULT_CONFIG_PATH)


def load_owners(path: str | Path | None = None) -> dict:
    """Lê o mapeamento de técnicas por pessoa (padrão: configs/owners.yaml)."""
    return _read_yaml(Path(path) if path else OWNERS_PATH)


# ---------------------------------------------------------------------------
# Diretórios definidos por variáveis de ambiente
# ---------------------------------------------------------------------------

def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def data_root() -> Path:
    """Diretório dos datasets (DATA_ROOT, padrão: ./data)."""
    return _env_path("DATA_ROOT", REPO_ROOT / "data")


def results_root(smoke: bool = False) -> Path:
    """Diretório dos resultados (RESULTS_ROOT, padrão: ./results).

    No modo smoke, os resultados vão sempre para ./results_smoke, nunca para results/.
    """
    if smoke:
        return REPO_ROOT / "results_smoke"
    return _env_path("RESULTS_ROOT", REPO_ROOT / "results")


def checkpoint_root() -> Path:
    """Diretório dos pesos salvos com --save-checkpoint (CHECKPOINT_ROOT, padrão: ./checkpoints)."""
    return _env_path("CHECKPOINT_ROOT", REPO_ROOT / "checkpoints")


def lr_dir(smoke: bool = False) -> Path:
    """Diretório dos arquivos configs/lr/<tecnica>.yaml (no smoke, results_smoke/lr)."""
    return results_root(smoke=True) / "lr" if smoke else LR_DIR


# ---------------------------------------------------------------------------
# Acesso à configuração
# ---------------------------------------------------------------------------

def dataset_cfg(cfg: dict, dataset: str) -> dict:
    try:
        return cfg["datasets"][dataset]
    except KeyError:
        known = ", ".join(cfg["datasets"])
        raise KeyError(f"Dataset desconhecido: '{dataset}'. Opções: {known}.") from None


def scenario_cfg(cfg: dict, dataset: str, scenario: str) -> dict:
    scenarios = dataset_cfg(cfg, dataset)["scenarios"]
    try:
        return scenarios[scenario]
    except KeyError:
        known = ", ".join(scenarios)
        raise KeyError(
            f"Cenário desconhecido para {dataset}: '{scenario}'. Opções: {known}."
        ) from None


def plan_datasets(cfg: dict) -> list[str]:
    """Datasets que entram no plano de experimentos (exclui o dataset fake)."""
    return [name for name, d in cfg["datasets"].items() if d.get("in_plan", True)]


def lr_grid(cfg: dict, technique: str) -> list[float]:
    """Grade do LR principal (no lpft, o LR da fase 2)."""
    grids = cfg["lr_search"]["grids"]
    return [float(v) for v in grids.get(technique, grids["default"])]


def lp_lr_grid(cfg: dict) -> list[float]:
    """Grade do lp_lr do lpft (etapa 1 da busca): a mesma grade do lp."""
    return lr_grid(cfg, "lp")


# ---------------------------------------------------------------------------
# Responsáveis
# ---------------------------------------------------------------------------

def owner_techniques(owners: dict, owner: str) -> list[str]:
    try:
        return list(owners["owners"][owner]["techniques"])
    except KeyError:
        known = ", ".join(owners["owners"])
        raise KeyError(f"Pessoa desconhecida: '{owner}'. Opções: {known}.") from None


def owner_of(owners: dict, technique: str) -> str:
    for owner, info in owners["owners"].items():
        if technique in info["techniques"]:
            return owner
    raise KeyError(f"A técnica '{technique}' não tem responsável em configs/owners.yaml.")


def selection_owner(owners: dict) -> str:
    return owners["selection_owner"]


# ---------------------------------------------------------------------------
# Learning rate escolhido pela busca (um arquivo por técnica)
# ---------------------------------------------------------------------------

def lr_file(technique: str, directory: Path | None = None) -> Path:
    return (directory or LR_DIR) / f"{technique}.yaml"


def _missing_lr(technique: str, dataset: str, path: Path, what: str, option: str) -> MissingLRError:
    return MissingLRError(
        f"Não há {what} definido para a técnica '{technique}' no dataset "
        f"'{dataset}' ({path}). Rode antes a busca de LR:\n"
        f"  python -m tlsel.cli.lr_search --technique {technique} --dataset {dataset}\n"
        f"ou informe o valor explicitamente com {option}."
    )


def load_lr(technique: str, dataset: str, directory: Path | None = None) -> float:
    """Lê o LR escolhido para (técnica, dataset). Falha com mensagem clara se não existir.

    No lpft, o arquivo guarda um dicionário por dataset ({"lp_lr": ..., "lr": ...}) e esta
    função devolve o LR da fase 2 (``lr``).
    """
    path = lr_file(technique, directory)
    values = _read_yaml(path) if path.exists() else {}
    value = values.get(dataset)
    if isinstance(value, dict):
        value = value.get("lr")
    if value is None:
        raise _missing_lr(technique, dataset, path, "learning rate", "--lr")
    return float(value)


def load_lp_lr(dataset: str, directory: Path | None = None) -> float:
    """Lê o LR da fase 1 do lpft (``lp_lr``) escolhido pela busca para o dataset."""
    path = lr_file("lpft", directory)
    values = _read_yaml(path) if path.exists() else {}
    value = values.get(dataset)
    if not isinstance(value, dict) or value.get("lp_lr") is None:
        raise _missing_lr("lpft", dataset, path, "lp_lr (LR da fase 1)", "--lp-lr")
    return float(value["lp_lr"])


def save_lr(technique: str, dataset: str, lr: float | None = None,
            directory: Path | None = None, lp_lr: float | None = None) -> Path:
    """Grava o LR escolhido em <diretório>/<tecnica>.yaml, preservando os outros datasets.

    Nas técnicas comuns, cada dataset tem um número. No lpft, cada dataset tem um
    dicionário com ``lp_lr`` (fase 1) e ``lr`` (fase 2), que podem ser gravados em momentos
    diferentes (primeiro o lp_lr, depois o lr).
    """
    path = lr_file(technique, directory)
    values = _read_yaml(path) if path.exists() else {}
    if technique == "lpft":
        entry = values.get(dataset) if isinstance(values.get(dataset), dict) else {}
        if lp_lr is not None:
            entry["lp_lr"] = float(lp_lr)
        if lr is not None:
            entry["lr"] = float(lr)
        values[dataset] = entry
    else:
        values[dataset] = float(lr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Learning rate escolhido para '{technique}' (gerado por tlsel.cli.lr_search).\n")
        if technique == "lpft":
            f.write("# lp_lr: LR da fase 1 (só a cabeça); lr: LR da fase 2 (rede inteira).\n")
        yaml.safe_dump(values, f, sort_keys=True)
    return path
