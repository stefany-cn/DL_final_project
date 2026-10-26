"""Smoke test: todas as técnicas, uma busca de LR curta e as duas variantes da seleção."""

from __future__ import annotations

import argparse
import time

from tlsel import config as C
from tlsel.cli.common import new_parser
from tlsel.cli.lr_search import search
from tlsel.results import iter_records, validate_run_record, validate_selection_record
from tlsel.runner import execute_run
from tlsel.selection import VARIANTS, run_selection
from tlsel.techniques import TECHNIQUES


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.smoke",
        "Smoke test do pipeline (modo --smoke, resultados em results_smoke/). Sem --real, "
        "usa o dataset fake, sem download. Com --real, usa o cenário de smoke de cada "
        "dataset real (faz download dos dados e dos pesos).",
    )
    p.add_argument("--real", action="store_true", help="Usa os datasets reais em vez do fake.")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None, help="Dispositivo.")
    p.add_argument("--force", action="store_true",
                   help="Refaz tudo (por padrão, também pula o que já está em results_smoke/).")
    p.add_argument("--config", default=None, help="Arquivo de configuração.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = C.load_config(args.config)
    owners = C.load_owners()
    if args.real:
        targets = list(cfg["smoke"]["real_scenarios"].items())
    else:
        targets = [("fake", cfg["lr_search"]["scenario"]["fake"])]
    opts = dict(smoke=True, force=args.force, device=args.device)
    start = time.perf_counter()

    for dataset, scenario in targets:
        print(f"\n##### Smoke em {dataset}/{scenario} #####")
        for technique in cfg["smoke"]["lr_search_techniques"]:
            search(cfg, owners, technique, dataset, **opts)
        for technique in TECHNIQUES:
            execute_run(cfg, owners, kind="train", dataset=dataset, scenario=scenario,
                        technique=technique, seed=0, **opts)
        for variant in VARIANTS:
            run_selection(cfg, dataset=dataset, scenario=scenario, seed=0, variant=variant, **opts)

    # Confere o formato de tudo o que foi gravado.
    root = C.results_root(smoke=True)
    n = 0
    for kind, check in (("runs", validate_run_record), ("lr_search", validate_run_record),
                        ("selection", validate_selection_record)):
        for _, record in iter_records(root, kind):
            check(record)
            n += 1
    print(f"\nSmoke concluído em {time.perf_counter() - start:.0f}s; "
          f"{n} arquivos JSON verificados em {root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
