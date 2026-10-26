"""Testes do envio automático (commit e push por execução) com um "GitHub" local."""

import shutil
import subprocess

import pytest

from tlsel.autosave import AutoSaver

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git não instalado")


def git(cwd, *args):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _clone(remote, path):
    subprocess.run(["git", "clone", str(remote), str(path)], capture_output=True, check=True)
    git(path, "config", "user.name", "Teste")
    git(path, "config", "user.email", "teste@example.com")


@pytest.fixture
def repos(tmp_path):
    """Um repositório remoto (bare) e um clone de trabalho com um commit inicial."""
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    work = tmp_path / "work"
    _clone(remote, work)
    (work / "README.md").write_text("x\n", encoding="utf-8")
    git(work, "add", "README.md")
    git(work, "commit", "-m", "inicial")
    git(work, "push", "-u", "origin", "main")
    return remote, work


def _write(repo, rel, text="{}"):
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _remote_files(remote):
    return set(git(remote, "ls-tree", "-r", "--name-only", "main").splitlines())


def test_save_commits_and_pushes_only_given_files(repos, tmp_path):
    remote, work = repos
    other = _write(work, "rascunho.txt")  # não deve ir junto
    saver = AutoSaver(work, tmp_path / "backup", log=lambda *_: None)
    assert saver.save([_write(work, "results/runs/a/seed0.json")], "resultados: a")
    files = _remote_files(remote)
    assert "results/runs/a/seed0.json" in files
    assert "rascunho.txt" not in files and other.exists()
    assert git(remote, "log", "-1", "--format=%s", "main") == "resultados: a"


def test_save_rebases_on_top_of_other_pushes(repos, tmp_path):
    remote, work = repos
    colleague = tmp_path / "colleague"
    _clone(remote, colleague)
    _write(colleague, "results/runs/b/seed0.json")
    git(colleague, "add", ".")
    git(colleague, "commit", "-m", "colega")
    git(colleague, "push")
    saver = AutoSaver(work, None, log=lambda *_: None)
    assert saver.save([_write(work, "results/runs/a/seed0.json")], "resultados: a")
    assert {"results/runs/a/seed0.json", "results/runs/b/seed0.json"} <= _remote_files(remote)


def test_push_failure_backs_up_and_retries(repos, tmp_path):
    remote, work = repos
    backup = tmp_path / "backup"
    messages = []
    saver = AutoSaver(work, backup, log=messages.append)
    git(work, "remote", "set-url", "origin", str(tmp_path / "nao_existe.git"))

    assert not saver.save([_write(work, "results/runs/a/seed0.json")], "resultados: a")
    assert (backup / "results/runs/a/seed0.json").exists()
    assert any("AVISO" in m for m in messages)

    git(work, "remote", "set-url", "origin", str(remote))
    assert saver.save([_write(work, "results/runs/b/seed0.json")], "resultados: b")
    assert {"results/runs/a/seed0.json", "results/runs/b/seed0.json"} <= _remote_files(remote)
    assert not (backup / "results/runs/a/seed0.json").exists()


def test_start_restores_files_from_backup(repos, tmp_path):
    remote, work = repos
    backup = tmp_path / "backup"
    _write(backup, "results/runs/c/seed1.json", '{"x": 1}')
    AutoSaver(work, backup, log=lambda *_: None).start()
    assert (work / "results/runs/c/seed1.json").read_text(encoding="utf-8") == '{"x": 1}'
    assert "results/runs/c/seed1.json" in _remote_files(remote)
    assert not (backup / "results/runs/c/seed1.json").exists()
