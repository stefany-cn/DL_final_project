"""Junta todos os JSON de runs/ em summary.csv e verifica a completude do plano."""

from __future__ import annotations

from pathlib import Path

from analysis.common import base_parser, load_runs
from tlsel.config import load_config, load_owners
from tlsel.planning import build_plan, write_plan_csv
from tlsel.results import RUN_FIELDS


def main(argv: list[str] | None = None) -> int:
    args = base_parser("python -m analysis.aggregate",
                       "Gera <results-root>/summary.csv (uma linha por treino principal) e "
                       "<results-root>/completeness.csv (plano com o status de cada execução)."
                       ).parse_args(argv)
    root = Path(args.results_root)
    runs = load_runs(root)
    if runs.empty:
        print(f"Aviso: nenhum treino principal em {root}/runs.")
        runs = runs.reindex(columns=list(RUN_FIELDS))
    runs = runs.sort_values(["dataset", "scenario", "technique", "seed"]) if len(runs) else runs
    root.mkdir(parents=True, exist_ok=True)
    runs.to_csv(root / "summary.csv", index=False)
    print(f"{len(runs)} treinos em {root / 'summary.csv'}")

    plan = build_plan(load_config(), load_owners(), root)
    write_plan_csv(plan, root / "completeness.csv")
    missing = [r for r in plan if r["status"] == "pending"]
    print(f"Completude: {len(plan) - len(missing)}/{len(plan)} execuções do plano concluídas.")
    for kind in ("lr_search", "train", "selection"):
        n = sum(r["kind"] == kind for r in missing)
        if n:
            print(f"  faltam {n} de {kind} (detalhes em {root / 'completeness.csv'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
