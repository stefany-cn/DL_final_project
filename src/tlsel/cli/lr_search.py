"""Busca de learning rate: 3 valores, seed 0, no cenário com menos dados de cada dataset.

No lpft, a busca tem duas etapas por dataset: primeiro escolhe o lp_lr (só a fase 1, com a
grade do lp e lpft.lp_epochs fixo); depois, com esse lp_lr, escolhe o LR da fase 2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tlsel import config as C
from tlsel.cli.common import add_execution_args, make_saver, new_parser
from tlsel.results import load_json, lr_search_json_path
from tlsel.runner import execute_run
from tlsel.techniques import TECHNIQUES, get_technique


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.lr_search",
        "Testa a grade de learning rates de cada técnica (config lr_search), com a seed 0 "
        "no cenário com menos dados, escolhe o valor com maior F1 macro na validação e "
        "grava configs/lr/<tecnica>.yaml. No lpft, escolhe primeiro o lp_lr (fase 1) e "
        "depois o LR da fase 2. Pula valores já testados.",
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


def choose_best_lr(root: Path, dataset: str, technique: str, grid: list[float],
                   stage: str = "lr") -> tuple[float, float]:
    """Melhor valor da grade pelo F1 macro na validação (empate: o primeiro da grade)."""
    best = None
    for lr in grid:
        path = lr_search_json_path(root, dataset, technique, lr, stage=stage)
        if not path.exists():
            raise FileNotFoundError(f"Falta o resultado da busca: {path}")
        f1 = load_json(path)["val_f1_macro"]
        if best is None or f1 > best[1]:
            best = (lr, f1)
    return best


def search(cfg: dict, owners: dict, technique: str, dataset: str, *, smoke=False, force=False,
           device=None, num_workers=None, save=True, results_root: Path | None = None,
           lr_directory: Path | None = None, saver=None, log=print) -> float:
    scenario = cfg["lr_search"]["scenario"][dataset]
    seed = cfg["lr_search"]["seed"]
    root = Path(results_root) if results_root else C.results_root(smoke)
    lr_directory = lr_directory or C.lr_dir(smoke)
    run = dict(dataset=dataset, scenario=scenario, technique=technique, seed=seed, smoke=smoke,
               force=force, device=device, num_workers=num_workers, results_root=root,
               saver=saver, log=log)

    def record(lr_value=None, lp_lr=None):
        if save:
            path = C.save_lr(technique, dataset, lr_value, lr_directory, lp_lr=lp_lr)
            log(f"Gravado em {path}")
            if saver is not None:
                saver.save([path], f"learning rate: {technique}/{dataset}")

    lp_lr = None
    if get_technique(technique).two_phase:
        lp_grid = C.lp_lr_grid(cfg)
        log(f"\n=== Busca de LR, etapa 1 (lp_lr): {technique} em {dataset}/{scenario}, grade {lp_grid} ===")
        for value in lp_grid:
            execute_run(cfg, owners, kind="lr_search_lp", lp_lr=value, **run)
        lp_lr, f1 = choose_best_lr(root, dataset, technique, lp_grid, stage="lp_lr")
        log(f"Melhor lp_lr para {technique}/{dataset}: {lp_lr:g} (val_f1_macro={f1:.4f})")
        record(lp_lr=lp_lr)

    grid = C.lr_grid(cfg, technique)
    step = "etapa 2 (LR da fase 2)" if lp_lr is not None else "LR"
    log(f"\n=== Busca de {step}: {technique} em {dataset}/{scenario}, grade {grid} ===")
    for lr in grid:
        rec = execute_run(cfg, owners, kind="lr_search", lr=lr, lp_lr=lp_lr, **run)
        if lp_lr is not None and rec.get("lpft_lp_lr") != lp_lr:
            log(f"  Aviso: o resultado com lr={lr:g} usou lp_lr={rec.get('lpft_lp_lr')}, "
                f"diferente do escolhido ({lp_lr:g}). Refaça com --force se o grupo concordar.")
    best_lr, best_f1 = choose_best_lr(root, dataset, technique, grid)
    log(f"Melhor LR para {technique}/{dataset}: {best_lr:g} (val_f1_macro={best_f1:.4f})")
    record(lr_value=best_lr)
    return best_lr


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    owners = C.load_owners()
    try:
        techniques = args.technique or C.owner_techniques(owners, args.owner)
        datasets = args.dataset or C.plan_datasets(cfg)
        saver = make_saver(args)
        for technique in techniques:
            for dataset in datasets:
                search(cfg, owners, technique, dataset, smoke=args.smoke, force=args.force,
                       device=args.device, num_workers=args.num_workers,
                       save=not args.no_save, saver=saver)
        if saver is not None:
            saver.flush()
    except (KeyError, ValueError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
