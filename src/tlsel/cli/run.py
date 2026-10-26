"""Uma execução de treino principal."""

from __future__ import annotations

import argparse
import sys

from tlsel.cli.common import add_execution_args, make_saver, new_parser
from tlsel.config import MissingLRError, load_config, load_owners
from tlsel.runner import execute_run
from tlsel.techniques import TECHNIQUES


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.run",
        "Roda um treino principal (dataset, cenário, técnica e seed) e grava "
        "results/runs/<dataset>/<cenario>/<tecnica>/seed<k>.json e _preds.npz. "
        "Pula a execução se o JSON já existir (use --force para refazer).",
    )
    p.add_argument("--dataset", required=True, help="flowers102, bloodmnist ou fake.")
    p.add_argument("--scenario", required=True, help="k5, k10, frac10, frac100 ou tiny (fake).")
    p.add_argument("--technique", required=True, choices=TECHNIQUES, metavar="TECNICA",
                   help=f"ID da técnica: {', '.join(TECHNIQUES)}.")
    p.add_argument("--seed", type=int, required=True, help="Seed (dados e inicialização).")
    p.add_argument("--lr", type=float, default=None,
                   help="Learning rate explícito. Sem ele, usa configs/lr/<tecnica>.yaml.")
    p.add_argument("--lp-lr", type=float, default=None,
                   help="Só no lpft: LR da fase 1 explícito. Sem ele, usa configs/lr/lpft.yaml.")
    p.add_argument("--save-checkpoint", action="store_true",
                   help="Salva os pesos finais em CHECKPOINT_ROOT (fora do git).")
    add_execution_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    try:
        execute_run(
            cfg, load_owners(), kind="train", dataset=args.dataset, scenario=args.scenario,
            technique=args.technique, seed=args.seed, lr=args.lr, lp_lr=args.lp_lr,
            smoke=args.smoke, force=args.force, device=args.device,
            num_workers=args.num_workers, save_checkpoint=args.save_checkpoint,
            saver=make_saver(args),
        )
    except (MissingLRError, KeyError, ValueError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
