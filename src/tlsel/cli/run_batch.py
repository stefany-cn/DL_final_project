"""Todas as execuções de uma pessoa, pulando as já concluídas."""

from __future__ import annotations

import argparse
import sys

from tlsel import config as C
from tlsel.cli.common import add_execution_args, make_saver, new_parser
from tlsel.planning import build_plan
from tlsel.runner import execute_run
from tlsel.selection import run_selection


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.run_batch",
        "Roda todos os treinos principais de uma pessoa (definidos em configs/owners.yaml), "
        "pulando os já concluídos. Pode ser executado de novo depois de uma desconexão do "
        "Colab sem repetir trabalho. Com --smoke, roda só a primeira seed de cada cenário.",
    )
    p.add_argument("--owner", required=True, help="Letra da pessoa (A, B, C ou D).")
    p.add_argument("--dataset", default=None, help="Filtra por dataset.")
    p.add_argument("--scenario", default=None, help="Filtra por cenário.")
    p.add_argument("--technique", default=None, help="Filtra por técnica.")
    p.add_argument("--seed", type=int, default=None, help="Filtra por seed.")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--include-selection", action="store_true",
                     help="Inclui as medições da seleção automática (só para a pessoa responsável).")
    sel.add_argument("--only-selection", action="store_true",
                     help="Roda só as medições da seleção automática, sem os treinos.")
    p.add_argument("--dry-run", action="store_true",
                   help="Só lista o que seria executado.")
    add_execution_args(p)
    return p


def _matches(row: dict, args) -> bool:
    return ((args.dataset is None or row["dataset"] == args.dataset)
            and (args.scenario is None or row["scenario"] == args.scenario)
            and (args.technique is None or row["technique"] == args.technique)
            and (args.seed is None or int(row["seed"]) == args.seed))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    owners = C.load_owners()
    C.owner_techniques(owners, args.owner)  # valida a letra

    sel_owner = C.selection_owner(owners)
    if args.only_selection:
        if sel_owner != args.owner:
            print(f"Erro: a seleção é responsabilidade da pessoa {sel_owner}.", file=sys.stderr)
            return 2
        kinds = {"selection"}
    elif args.include_selection:
        kinds = {"train"}
        if sel_owner == args.owner:
            kinds.add("selection")
        else:
            print(f"Aviso: a seleção é responsabilidade da pessoa {sel_owner}; "
                  f"--include-selection ignorado.")
    else:
        kinds = {"train"}
    rows = [r for r in build_plan(cfg, owners, C.results_root(args.smoke))
            if r["owner"] == args.owner and r["kind"] in kinds and _matches(r, args)]
    if args.smoke:
        # No smoke, só a primeira seed de cada (dataset, cenário).
        first = {}
        for r in rows:
            first.setdefault((r["kind"], r["dataset"], r["scenario"]), int(r["seed"]))
        rows = [r for r in rows if int(r["seed"]) == first[(r["kind"], r["dataset"], r["scenario"])]]
    # Seleção primeiro: é rápida e independe do LR.
    rows.sort(key=lambda r: r["kind"] != "selection")

    pending = [r for r in rows if r["status"] == "pending" or args.force]
    print(f"Pessoa {args.owner}: {len(rows)} execuções no filtro, {len(pending)} a rodar.")
    if args.dry_run:
        for r in pending:
            print(f"  {r['kind']:9s} {r['dataset']}/{r['scenario']}/"
                  f"{r['technique'] or r['variant']}/seed{r['seed']}")
        return 0

    saver = make_saver(args)
    missing_lr = set()
    for i, r in enumerate(pending, 1):
        print(f"\n({i}/{len(pending)})")
        common = dict(dataset=r["dataset"], scenario=r["scenario"], seed=int(r["seed"]),
                      smoke=args.smoke, force=args.force, device=args.device,
                      num_workers=args.num_workers, saver=saver)
        if r["kind"] == "selection":
            run_selection(cfg, variant=r["variant"], **common)
            continue
        key = (r["technique"], r["dataset"])
        if key in missing_lr:
            continue
        try:
            execute_run(cfg, owners, kind="train", technique=r["technique"], **common)
        except C.MissingLRError as e:
            print(f"Erro: {e}", file=sys.stderr)
            missing_lr.add(key)
    if saver is not None:
        saver.flush()

    if missing_lr:
        print("\nTreinos não rodados por falta de LR (rode a busca de LR antes):", file=sys.stderr)
        for technique, dataset in sorted(missing_lr):
            print(f"  python -m tlsel.cli.lr_search --technique {technique} --dataset {dataset}",
                  file=sys.stderr)
        return 1
    print("\nLote concluído.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
