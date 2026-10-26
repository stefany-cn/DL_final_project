"""Estatísticas por (dataset, cenário, técnica) e testes pareados de Wilcoxon com correção de Holm.

Saídas em <results-root>/tables/:
- summary_stats.csv / .tex: média, desvio padrão e IC 95% (t de Student) de test_acc e test_f1_macro;
- wilcoxon.csv / .tex: comparações pareadas por (cenário, seed), agrupando os cenários de cada dataset;
- h2_std.csv: desvio padrão entre seeds de lpft e ft por cenário (H2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from analysis.common import (
    STAGE_TECHNIQUES, TECHNIQUES, base_parser, load_runs, load_selection, require_data,
    scenario_order, selection_with_f1, tables_dir, to_booktabs,
)

METRICS = ("test_acc", "test_f1_macro")
BASE_COMPARISONS = [("lp", "ft"), ("lpft", "ft"), ("scratch", "ft")]
SELECTION_REFERENCES = ["stages_34", "stages_12", "best_stages"]


def ci95_halfwidth(values) -> float:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return float("nan")
    return float(sps.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))


def describe(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, scenario, technique), g in runs.groupby(["dataset", "scenario", "technique"]):
        row = {"dataset": dataset, "scenario": scenario, "technique": technique, "n_seeds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
            row[f"{m}_ci95"] = ci95_halfwidth(g[m])
        row["n_trainable_params"] = int(g["n_trainable_params"].iloc[0])
        rows.append(row)
    return sort_rows(pd.DataFrame(rows))


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por dataset, cenário (ordem do config) e técnica (ordem padrão)."""
    order = scenario_order()
    ds_rank = {d: i for i, d in enumerate(order)}
    sc_rank = {(d, s): i for d, scs in order.items() for i, s in enumerate(scs)}
    df = df.copy()
    df["_d"] = df["dataset"].map(ds_rank).fillna(99)
    df["_s"] = [sc_rank.get((d, s), 99) for d, s in zip(df["dataset"], df["scenario"])]
    if "technique" in df:
        df["_t"] = df["technique"].map({t: i for i, t in enumerate(TECHNIQUES)}).fillna(99)
    return df.sort_values([c for c in ("_d", "_s", "_t") if c in df]).drop(
        columns=[c for c in ("_d", "_s", "_t") if c in df]).reset_index(drop=True)


def method_scores(runs: pd.DataFrame, sel_f1: pd.DataFrame, dataset: str, method: str) -> pd.Series:
    """test_f1_macro de um método por (cenário, seed) em um dataset.

    ``method`` pode ser uma técnica, "best_stages" (a combinação stages_* com maior F1 médio
    no cenário) ou "auto_<variante>" (a combinação escolhida pela seleção em cada seed).
    """
    d = runs[runs["dataset"] == dataset]
    if method in TECHNIQUES:
        sub = d[d["technique"] == method]
    elif method == "best_stages":
        parts = []
        for _, g in d[d["technique"].isin(STAGE_TECHNIQUES)].groupby("scenario"):
            best = g.groupby("technique")["test_f1_macro"].mean().idxmax()
            parts.append(g[g["technique"] == best])
        sub = pd.concat(parts) if parts else d.iloc[0:0]
    elif method.startswith("auto_"):
        if sel_f1.empty:
            return pd.Series(dtype=float)
        variant = method.removeprefix("auto_")
        sub = sel_f1[(sel_f1["dataset"] == dataset) & (sel_f1["variant"] == variant)]
    else:
        raise ValueError(f"Método desconhecido: {method}")
    return sub.set_index(["scenario", "seed"])["test_f1_macro"].dropna()


def holm(pvalues) -> np.ndarray:
    """Correção de Holm (valores NaN são ignorados e permanecem NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid])]
    m, running = len(order), 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def paired_wilcoxon(a: pd.Series, b: pd.Series) -> dict:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    diff = joined["a"] - joined["b"]
    out = {"n_pairs": len(joined), "mean_diff": diff.mean(), "median_diff": diff.median(),
           "wins_a": int((diff > 0).sum()), "wins_b": int((diff < 0).sum()),
           "statistic": np.nan, "p_raw": np.nan}
    if len(joined) >= 2:
        if np.allclose(diff, 0):
            out["p_raw"] = 1.0
        else:
            res = sps.wilcoxon(joined["a"], joined["b"])
            out["statistic"], out["p_raw"] = float(res.statistic), float(res.pvalue)
    return out


def wilcoxon_table(runs: pd.DataFrame, sel_f1: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    comparisons = list(BASE_COMPARISONS)
    for v in variants:
        comparisons += [(f"auto_{v}", ref) for ref in SELECTION_REFERENCES]
    rows = []
    for dataset in scenario_order():
        for a, b in comparisons:
            res = paired_wilcoxon(method_scores(runs, sel_f1, dataset, a),
                                  method_scores(runs, sel_f1, dataset, b))
            rows.append({"dataset": dataset, "method_a": a, "method_b": b, **res})
    df = pd.DataFrame(rows)
    # Família de Holm: todas as comparações da tabela (os dois datasets).
    df["p_holm"] = holm(df["p_raw"])
    return df


def h2_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, scenario), g in runs.groupby(["dataset", "scenario"]):
        row = {"dataset": dataset, "scenario": scenario}
        for t in ("lpft", "ft"):
            vals = g.loc[g["technique"] == t, "test_f1_macro"]
            row[f"{t}_n"] = len(vals)
            row[f"{t}_std"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
        row["std_ratio_lpft_ft"] = row["lpft_std"] / row["ft_std"] if row["ft_std"] else np.nan
        rows.append(row)
    return sort_rows(pd.DataFrame(rows))


def main(argv: list[str] | None = None) -> int:
    args = base_parser("python -m analysis.stats", __doc__.splitlines()[0]).parse_args(argv)
    root = Path(args.results_root)
    runs = load_runs(root)
    if not require_data(runs, "treinos principais", root):
        return 0
    out = tables_dir(root)

    summary = describe(runs)
    summary.to_csv(out / "summary_stats.csv", index=False)
    pretty = pd.DataFrame({
        "Dataset": summary["dataset"], "Cenário": summary["scenario"],
        "Técnica": summary["technique"], "n": summary["n_seeds"],
        "Acurácia": [f"{m:.3f} ± {c:.3f}" for m, c in zip(summary["test_acc_mean"], summary["test_acc_ci95"])],
        "F1 macro": [f"{m:.3f} ± {c:.3f}" for m, c in zip(summary["test_f1_macro_mean"], summary["test_f1_macro_ci95"])],
    })
    to_booktabs(pretty, out / "summary_stats.tex",
                caption="Desempenho no teste (média ± IC 95\\% entre seeds).", label="tab:summary")

    sel = load_selection(root)
    sel_f1 = selection_with_f1(runs, sel)
    variants = sorted(sel["variant"].unique()) if not sel.empty else []
    wil = wilcoxon_table(runs, sel_f1, variants)
    wil.to_csv(out / "wilcoxon.csv", index=False)
    to_booktabs(
        wil[["dataset", "method_a", "method_b", "n_pairs", "mean_diff", "p_raw", "p_holm"]],
        out / "wilcoxon.tex",
        caption="Testes de Wilcoxon pareados por (cenário, seed), com correção de Holm.",
        label="tab:wilcoxon", float_fmt="{:.4f}")

    h2 = h2_table(runs)
    h2.to_csv(out / "h2_std.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(pretty.to_string(index=False))
        print()
        print(wil[["dataset", "method_a", "method_b", "n_pairs", "mean_diff", "p_raw", "p_holm"]]
              .to_string(index=False))
    print(f"\nTabelas gravadas em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
