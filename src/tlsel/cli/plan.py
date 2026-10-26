"""Gera experiments/plan.csv com todas as execuções previstas."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from tlsel import config as C
from tlsel.cli.common import new_parser
from tlsel.planning import build_plan, write_plan_csv


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.plan",
        "Gera uma linha por execução prevista (busca de LR, treinos principais e seleção), "
        "com responsável e status, em experiments/plan.csv.",
    )
    p.add_argument("--out", default=str(C.PLAN_PATH), help="Arquivo CSV de saída.")
    p.add_argument("--results-root", default=None,
                   help="Onde procurar resultados para preencher o status (padrão: RESULTS_ROOT).")
    p.add_argument("--config", default=None, help="Arquivo de configuração.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    root = Path(args.results_root) if args.results_root else C.results_root()
    rows = build_plan(cfg, C.load_owners(), root)
    write_plan_csv(rows, Path(args.out))
    kinds = Counter(r["kind"] for r in rows)
    done = sum(r["status"] == "done" for r in rows)
    print(f"{len(rows)} execuções gravadas em {args.out}: "
          f"{kinds['train']} treinos, {kinds['lr_search']} buscas de LR, "
          f"{kinds['selection']} seleções. Concluídas: {done}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
