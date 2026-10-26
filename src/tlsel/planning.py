"""Lista de todas as execuções previstas (busca de LR, treinos principais e seleção)."""

from __future__ import annotations

import csv
from pathlib import Path

from tlsel import config as C
from tlsel.results import lr_search_json_path, run_json_path, selection_json_path
from tlsel.techniques import TECHNIQUES, get_technique

# Na busca de LR, a coluna variant vale "lp_lr" nas linhas da etapa 1 do lpft.
PLAN_COLUMNS = ("owner", "kind", "dataset", "scenario", "technique", "variant", "seed",
                "lr_value", "status")
KINDS = ("lr_search", "train", "selection")


def build_plan(cfg: dict, owners: dict, results_root: Path | None = None,
               datasets: list[str] | None = None) -> list[dict]:
    """Gera uma linha por execução prevista, com o status ("done" ou "pending")."""
    root = Path(results_root) if results_root else C.results_root()
    datasets = datasets or C.plan_datasets(cfg)
    rows = []

    def add(**row):
        row = {col: row.get(col, "") for col in PLAN_COLUMNS}
        row["status"] = "done" if plan_row_path(row, root).exists() else "pending"
        rows.append(row)

    for technique in TECHNIQUES:
        owner = C.owner_of(owners, technique)
        for dataset in datasets:
            common = dict(owner=owner, kind="lr_search", dataset=dataset, technique=technique,
                          scenario=cfg["lr_search"]["scenario"][dataset],
                          seed=cfg["lr_search"]["seed"])
            if get_technique(technique).two_phase:
                # Etapa 1 do lpft: escolhe o lp_lr (coluna variant = "lp_lr").
                for lp_lr in C.lp_lr_grid(cfg):
                    add(**common, variant="lp_lr", lr_value=lp_lr)
            for lr in C.lr_grid(cfg, technique):
                add(**common, lr_value=lr)
    for technique in TECHNIQUES:
        owner = C.owner_of(owners, technique)
        for dataset in datasets:
            for scenario, scfg in C.dataset_cfg(cfg, dataset)["scenarios"].items():
                for seed in scfg["seeds"]:
                    add(owner=owner, kind="train", dataset=dataset, scenario=scenario,
                        technique=technique, seed=seed)
    sel_owner = C.selection_owner(owners)
    for variant in cfg["selection"]["variants"]:
        for dataset in datasets:
            for scenario, scfg in C.dataset_cfg(cfg, dataset)["scenarios"].items():
                for seed in scfg["seeds"]:
                    add(owner=sel_owner, kind="selection", dataset=dataset, scenario=scenario,
                        variant=variant, seed=seed)
    return rows


def plan_row_path(row: dict, root: Path) -> Path:
    """Caminho do JSON que marca a execução da linha como concluída."""
    if row["kind"] == "lr_search":
        stage = "lp_lr" if row["variant"] == "lp_lr" else "lr"
        return lr_search_json_path(root, row["dataset"], row["technique"],
                                   float(row["lr_value"]), stage=stage)
    if row["kind"] == "train":
        return run_json_path(root, row["dataset"], row["scenario"], row["technique"], int(row["seed"]))
    if row["kind"] == "selection":
        return selection_json_path(root, row["dataset"], row["scenario"], row["variant"], int(row["seed"]))
    raise ValueError(f"Tipo de execução desconhecido: {row['kind']}")


def write_plan_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
