"""Opções compartilhadas pelos comandos de execução."""

from __future__ import annotations

import argparse


def new_parser(prog: str, description: str) -> argparse.ArgumentParser:
    """ArgumentParser com a opção -h/--help descrita em português."""
    p = argparse.ArgumentParser(prog=prog, description=description, add_help=False)
    p.add_argument("-h", "--help", action="help", help="Mostra esta ajuda e sai.")
    return p


def add_execution_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--smoke", action="store_true",
        help="Teste rápido do pipeline: no máximo 1 época com poucos batches. "
             "Os resultados vão para results_smoke/, nunca para results/.",
    )
    parser.add_argument("--force", action="store_true",
                        help="Refaz execuções já concluídas (sobrescreve o JSON).")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None,
                        help="Dispositivo (padrão: cuda se disponível, senão cpu).")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Workers dos DataLoaders (padrão: valor do config).")
    parser.add_argument("--config", default=None,
                        help="Arquivo de configuração (padrão: configs/default.yaml).")
