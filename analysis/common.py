"""Funções comuns às análises: leitura dos resultados, cores, tabelas LaTeX e figuras."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tlsel.cli.common import new_parser  # noqa: E402
from tlsel.config import load_config, plan_datasets  # noqa: E402
from tlsel.results import iter_records  # noqa: E402
from tlsel.techniques import STAGE_TECHNIQUES, STAGES, TECHNIQUES  # noqa: E402

# Mesma cor para cada técnica em todos os gráficos.
TECHNIQUE_COLORS = {
    "scratch": "#7f7f7f",
    "lp": "#1f77b4",
    "ft": "#d62728",
    "lpft": "#9467bd",
    "stages_12": "#2ca02c",
    "stages_13": "#bcbd22",
    "stages_14": "#17becf",
    "stages_23": "#8c564b",
    "stages_24": "#e377c2",
    "stages_34": "#ff7f0e",
}
TECHNIQUE_LABELS = {
    "scratch": "Do zero", "lp": "LP", "ft": "FT", "lpft": "LP-FT",
    **{t: "E" + "+E".join(t.removeprefix("stages_")) for t in STAGE_TECHNIQUES},
}
VARIANT_LABELS = {"warmup": "Seleção (aquecimento)", "random_head": "Seleção (cabeça aleatória)"}
VARIANT_COLORS = {"warmup": "#000000", "random_head": "#555555"}
DATASET_LABELS = {"flowers102": "Flowers102", "bloodmnist": "BloodMNIST"}
BLOODMNIST_CLASSES = ["basófilo", "eosinófilo", "eritroblasto", "granulócito imaturo",
                      "linfócito", "monócito", "neutrófilo", "plaqueta"]


def base_parser(prog: str, description: str, with_out: bool = False) -> argparse.ArgumentParser:
    p = new_parser(prog, description)
    p.add_argument("--results-root", default="results",
                   help="Diretório dos resultados (results ou results_fake).")
    if with_out:
        p.add_argument("--out", default="figures", help="Diretório das figuras.")
    return p


def scenario_order(cfg: dict | None = None) -> dict[str, list[str]]:
    """Cenários de cada dataset do plano, do menor para o maior volume de dados."""
    cfg = cfg or load_config()
    return {d: list(cfg["datasets"][d]["scenarios"]) for d in plan_datasets(cfg)}


def tables_dir(results_root: Path) -> Path:
    path = Path(results_root) / "tables"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------

def load_runs(results_root: Path) -> pd.DataFrame:
    """Uma linha por treino principal (results/runs)."""
    rows = []
    for path, rec in iter_records(results_root, "runs"):
        rec = dict(rec)
        rec["trainable_modules"] = ",".join(rec["trainable_modules"])
        rec["preds_path"] = str(path.with_name(path.stem + "_preds.npz"))
        rows.append(rec)
    return pd.DataFrame(rows)


def load_selection(results_root: Path) -> pd.DataFrame:
    """Uma linha por medição da seleção, com os escores em colunas score_layer1..4."""
    rows = []
    for _, rec in iter_records(results_root, "selection"):
        row = {k: v for k, v in rec.items() if k not in ("scores", "ranking")}
        for stage, value in rec["scores"].items():
            row[f"score_{stage}"] = value
        row["ranking"] = ",".join(rec["ranking"])
        rows.append(row)
    return pd.DataFrame(rows)


def selection_with_f1(runs: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """Junta cada seleção com o test_f1_macro da combinação escolhida na mesma seed."""
    if sel.empty or runs.empty:
        return pd.DataFrame()
    f1 = runs[["dataset", "scenario", "seed", "technique", "test_f1_macro"]].rename(
        columns={"technique": "selected_technique"})
    return sel.merge(f1, on=["dataset", "scenario", "seed", "selected_technique"], how="left")


def require_data(df: pd.DataFrame, what: str, results_root) -> bool:
    if df.empty:
        print(f"Aviso: nenhum resultado de {what} em {results_root}; nada a fazer.")
        return False
    return True


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------

def _latex_escape(value) -> str:
    text = str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def to_booktabs(df: pd.DataFrame, path: Path, caption: str = "", label: str = "",
                float_fmt: str = "{:.3f}") -> None:
    """Grava uma tabela LaTeX no estilo booktabs (sem depender do jinja2)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else float_fmt.format(v)
        return _latex_escape(v)

    lines = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{" + "l" * len(df.columns) + "}")
    lines.append(r"\toprule")
    lines.append(" & ".join(_latex_escape(c) for c in df.columns) + r" \\")
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def setup_matplotlib() -> None:
    """Estilo limpo, com fontes legíveis em um artigo de duas colunas."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save_figure(fig, out_dir: Path, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"Figura: {out_dir / name}.pdf / .png")


__all__ = [
    "STAGES", "STAGE_TECHNIQUES", "TECHNIQUES", "TECHNIQUE_COLORS", "TECHNIQUE_LABELS",
    "VARIANT_LABELS", "VARIANT_COLORS", "DATASET_LABELS", "BLOODMNIST_CLASSES",
]
