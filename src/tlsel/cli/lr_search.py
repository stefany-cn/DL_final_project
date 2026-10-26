"""Busca de learning rate: 3 valores, seed 0, no cenário com menos dados de cada dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tlsel import config as C
from tlsel.cli.common import add_execution_args, new_parser
from tlsel.results import load_json, lr_search_json_path
from tlsel.runner import execute_run
from tlsel.techniques import TECHNIQUES


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.lr_search",
        "Testa a grade de learning rates de cada técnica (config lr_search), com a seed 0 "
        "no cenário com menos dados, escolhe o valor com maior F1 macro na validação e "
        "grava configs/lr/<tecnica>.yaml. Pula valores já testados.",
    )
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--technique", nargs="+", choices=TECHNIQUES, metavar="TECNICA",
                     help=f"Uma ou mais técnicas: {', '.join(TECHNIQUES)}.")
    who.add_argument("--owner", help="Todas as técnicas de uma pessoa (A, B, C ou D).")
    p.add_argument("--dataset", nargs="+", default=None,
                   help="Datasets (padrão: todos do plano, isto é, flowers102 e bloodmnist).")
    p.add_argument("--no-save", action="store_true",
                   help="Não grava configs/lr/<tecnica>.yaml; só mostra o melhor valor.")
    add_execution_args(p)
    return p


def choose_best_lr(root: Path, dataset: str, technique: str, grid: list[float]) -> tuple[float, float]:
    """Melhor LR da grade pelo F1 macro na validação (empate: o primeiro da grade)."""
    best = None
    for lr in grid:
        path = lr_search_json_path(root, dataset, technique, lr)
        if not path.exists():
            raise FileNotFoundError(f"Falta o resultado da busca: {path}")
        f1 = load_json(path)["val_f1_macro"]
        if best is None or f1 > best[1]:
            best = (lr, f1)
    return best


def search(cfg: dict, owners: dict, technique: str, dataset: str, *, smoke=False, force=False,
           device=None, num_workers=None, save=True) -> float:
    scenario = cfg["lr_search"]["scenario"][dataset]
    seed = cfg["lr_search"]["seed"]
    grid = C.lr_grid(cfg, technique)
    root = C.results_root(smoke)
    print(f"\n=== Busca de LR: {technique} em {dataset}/{scenario}, grade {grid} ===")
    for lr in grid:
        execute_run(cfg, owners, kind="lr_search", dataset=dataset, scenario=scenario,
                    technique=technique, seed=seed, lr=lr, smoke=smoke, force=force,
                    device=device, num_workers=num_workers)
    best_lr, best_f1 = choose_best_lr(root, dataset, technique, grid)
    print(f"Melhor LR para {technique}/{dataset}: {best_lr:g} (val_f1_macro={best_f1:.4f})")
    if save:
        path = C.save_lr(technique, dataset, best_lr, C.lr_dir(smoke))
        print(f"Gravado em {path}")
    return best_lr


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    owners = C.load_owners()
    try:
        techniques = args.technique or C.owner_techniques(owners, args.owner)
        datasets = args.dataset or C.plan_datasets(cfg)
        for technique in techniques:
            for dataset in datasets:
                search(cfg, owners, technique, dataset, smoke=args.smoke, force=args.force,
                       device=args.device, num_workers=args.num_workers, save=not args.no_save)
    except (KeyError, ValueError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
