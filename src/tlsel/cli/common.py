"""Opções compartilhadas pelos comandos de execução."""

from __future__ import annotations

import argparse
import os

from tlsel.autosave import AutoSaver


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
    parser.add_argument(
        "--autosave", action="store_true",
        help="Ao fim de cada execução, faz commit e push só dos arquivos dela. Se o envio "
             "falhar, avisa, copia os arquivos para a pasta de backup e tenta de novo depois.",
    )
    parser.add_argument(
        "--backup-dir", default=None,
        help="Pasta de backup do --autosave (padrão: variável BACKUP_ROOT; no Colab, "
             "uma pasta do Drive definida pela célula 3).",
    )


def make_saver(args) -> AutoSaver | None:
    """Cria o AutoSaver se --autosave foi pedido (nunca no modo smoke)."""
    if not getattr(args, "autosave", False):
        return None
    if args.smoke:
        print("Aviso: --autosave é ignorado no modo smoke (results_smoke/ não vai para o git).")
        return None
    saver = AutoSaver(backup_root=args.backup_dir or os.environ.get("BACKUP_ROOT"))
    saver.start()
    return saver
