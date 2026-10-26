"""Progresso por pessoa: execuções concluídas e pendentes."""

from __future__ import annotations

import argparse
from pathlib import Path

from tlsel import config as C
from tlsel.cli.common import new_parser
from tlsel.planning import KINDS, build_plan

KIND_LABELS = {"lr_search": "busca de LR", "train": "treinos", "selection": "seleção"}


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.status",
        "Lê os resultados existentes e mostra, por pessoa, quantas execuções estão "
        "concluídas, quantas faltam e quais estão faltando.",
    )
    p.add_argument("--results-root", default=None, help="Diretório dos resultados (padrão: RESULTS_ROOT).")
    p.add_argument("--owner", default=None, help="Mostra só uma pessoa.")
    p.add_argument("--max-list", type=int, default=20,
                   help="Máximo de pendências listadas por pessoa (0 para não listar, -1 para todas).")
    p.add_argument("--config", default=None, help="Arquivo de configuração.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    owners = C.load_owners()
    root = Path(args.results_root) if args.results_root else C.results_root()
    rows = build_plan(cfg, owners, root)
    print(f"Resultados em: {root}\n")

    total_done = sum(r["status"] == "done" for r in rows)
    print(f"Geral: {total_done}/{len(rows)} concluídas, {len(rows) - total_done} pendentes.\n")
    for owner in owners["owners"]:
        if args.owner and owner != args.owner:
            continue
        mine = [r for r in rows if r["owner"] == owner]
        done = sum(r["status"] == "done" for r in mine)
        parts = []
        for kind in KINDS:
            k = [r for r in mine if r["kind"] == kind]
            if k:
                parts.append(f"{KIND_LABELS[kind]} {sum(r['status'] == 'done' for r in k)}/{len(k)}")
        print(f"Pessoa {owner}: {done}/{len(mine)} concluídas  ({'; '.join(parts)})")
        pending = [r for r in mine if r["status"] == "pending"]
        limit = len(pending) if args.max_list < 0 else args.max_list
        for r in pending[:limit]:
            what = r["technique"] or r["variant"]
            extra = ""
            if r["kind"] == "lr_search":
                name = "lp_lr" if r["variant"] == "lp_lr" else "lr"
                extra = f" {name}={r['lr_value']:g}"
            print(f"    pendente: {r['kind']:9s} {r['dataset']}/{r['scenario']}/{what}/seed{r['seed']}{extra}")
        if len(pending) > limit:
            print(f"    ... e mais {len(pending) - limit} pendentes (use --max-list -1 para ver todas).")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
