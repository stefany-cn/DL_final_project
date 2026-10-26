"""Envio automático de cada resultado ao GitHub, com cópia de segurança.

Depois de cada execução, os arquivos daquela execução recebem um commit próprio e são
enviados (``git pull --rebase --autostash`` e ``git push``). Se o envio falhar, o lote não é
interrompido: o aviso aparece na tela, os arquivos são copiados para a pasta de backup (no
Colab, uma pasta do Drive) e o envio é tentado de novo na próxima execução. Ao começar, os
arquivos do backup que não estão no repositório são recuperados e enviados.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from tlsel.config import REPO_ROOT


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    line = lines[-1] if lines else "erro desconhecido"
    # Nunca mostra credenciais embutidas na URL do repositório.
    return re.sub(r"://[^/@\s]+@", "://***@", line)[:200]


class AutoSaver:
    def __init__(self, repo_root: Path = REPO_ROOT, backup_root: Path | str | None = None,
                 log: Callable[[str], None] = print):
        self.repo_root = Path(repo_root).resolve()
        self.backup_root = Path(backup_root) if backup_root else None
        self.log = log
        self.to_commit: list[str] = []   # caminhos (relativos ao repositório) sem commit
        self.unsynced: set[str] = set()  # caminhos ainda não confirmados no GitHub

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Recupera do backup o que ainda não está no repositório e tenta enviar."""
        restored = self._restore_backup()
        if restored:
            self.log(f"[git] {len(restored)} arquivo(s) recuperado(s) do backup "
                     f"({self.backup_root}); tentando enviar.")
            self._queue(restored)
            self._sync("resultados: envio de arquivos do backup")

    def save(self, paths, message: str) -> bool:
        """Faz commit e push só dos arquivos indicados. Nunca levanta exceção por falha do git."""
        rels = []
        for p in paths:
            rel = self._rel(p)
            if rel is None:
                self.log(f"  [git] Aviso: {p} está fora do repositório e não será enviado.")
            else:
                rels.append(rel)
        self._queue(rels)
        return self._sync(message)

    def flush(self) -> bool:
        """Tenta de novo enviar o que ficou pendente (usado no fim de cada lote)."""
        if not (self.to_commit or self.unsynced):
            return True
        return self._sync("resultados: envio pendente")

    # ------------------------------------------------------------------
    # Git
    # ------------------------------------------------------------------

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(["git", *args], cwd=self.repo_root, capture_output=True,
                                  text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as e:
            return subprocess.CompletedProcess(["git", *args], 1, "", str(e))

    def _rel(self, path) -> str | None:
        try:
            return Path(path).resolve().relative_to(self.repo_root).as_posix()
        except ValueError:
            return None

    def _queue(self, rels: list[str]) -> None:
        for rel in rels:
            if rel not in self.to_commit:
                self.to_commit.append(rel)
            self.unsynced.add(rel)

    def _commit(self, message: str) -> tuple[bool, str]:
        if not self.to_commit:
            return True, ""
        add = self._git("add", "--", *self.to_commit)
        if add.returncode:
            return False, "git add falhou: " + _last_line(add.stderr)
        staged = self._git("diff", "--cached", "--quiet", "--", *self.to_commit)
        if staged.returncode == 0:  # nada mudou nesses arquivos
            self.to_commit.clear()
            return True, ""
        commit = self._git("commit", "-m", message, "--", *self.to_commit)
        if commit.returncode:
            return False, "git commit falhou: " + _last_line(commit.stderr or commit.stdout)
        self.to_commit.clear()
        return True, ""

    def _push(self) -> tuple[bool, str]:
        pull = self._git("pull", "--rebase", "--autostash")
        if pull.returncode:
            self._git("rebase", "--abort")
            return False, "git pull falhou: " + _last_line(pull.stderr or pull.stdout)
        push = self._git("push")
        if push.returncode:
            return False, "git push falhou: " + _last_line(push.stderr)
        return True, ""

    def _sync(self, message: str) -> bool:
        ok, reason = self._commit(message)
        if ok:
            ok, reason = self._push()
        if ok:
            self._drop_backup(self.unsynced)
            self.unsynced.clear()
            self.log("  [git] enviado ao GitHub.")
            return True
        copied = self._backup(self.unsynced)
        where = f" Cópia de segurança em {self.backup_root}." if copied else ""
        self.log(f"  [git] AVISO: não foi possível enviar ao GitHub ({reason}).{where} "
                 f"O envio será tentado de novo na próxima execução; o lote continua.")
        return False

    # ------------------------------------------------------------------
    # Backup
    # ------------------------------------------------------------------

    def _backup(self, rels) -> int:
        if not self.backup_root:
            return 0
        n = 0
        for rel in rels:
            src = self.repo_root / rel
            if src.exists():
                dst = self.backup_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n += 1
        return n

    def _drop_backup(self, rels) -> None:
        if not self.backup_root:
            return
        for rel in rels:
            path = self.backup_root / rel
            if path.exists():
                path.unlink()

    def _restore_backup(self) -> list[str]:
        if not self.backup_root or not self.backup_root.exists():
            return []
        rels = []
        for src in sorted(p for p in self.backup_root.rglob("*") if p.is_file()):
            rel = src.relative_to(self.backup_root).as_posix()
            dst = self.repo_root / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            rels.append(rel)
        return rels
