"""Seleção automática de blocos para um (dataset, cenário, seed)."""

from __future__ import annotations

import argparse
import sys

from tlsel.cli.common import add_execution_args, make_saver, new_parser
from tlsel.config import load_config
from tlsel.selection import VARIANTS, run_selection


def build_parser() -> argparse.ArgumentParser:
    p = new_parser(
        "python -m tlsel.cli.select",
        "Mede a norma relativa do gradiente de cada estágio da ResNet-18 e escolhe os 2 "
        "estágios a ajustar. Grava results/selection/<dataset>/<cenario>/<variante>/seed<k>.json.",
    )
    p.add_argument("--dataset", required=True, help="flowers102, bloodmnist ou fake.")
    p.add_argument("--scenario", required=True, help="Cenário do dataset.")
    p.add_argument("--seed", type=int, required=True, help="Seed.")
    p.add_argument("--variant", choices=VARIANTS + ("both",), default="both",
                   help="warmup (aquecimento da cabeça, principal), random_head (ablação) "
                        "ou both (padrão).")
    add_execution_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    variants = VARIANTS if args.variant == "both" else (args.variant,)
    try:
        saver = make_saver(args)
        for variant in variants:
            run_selection(cfg, dataset=args.dataset, scenario=args.scenario, seed=args.seed,
                          variant=variant, smoke=args.smoke, force=args.force,
                          device=args.device, num_workers=args.num_workers, saver=saver)
    except (KeyError, ValueError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
