"""Métricas da seleção automática (P2/H3).

Para cada (dataset, cenário, seed, variante), compara a combinação escolhida com as 6
combinações stages_* treinadas na mesma seed. Saídas em <results-root>/tables/:
- p2_per_seed.csv: acerto, posição (1 a 6), regret e referências de cada medição;
- p2_summary.csv / .tex: taxa de acerto, posição média e regret médio por (dataset, cenário, variante);
- p2_stage_frequency.csv: quantas vezes cada estágio foi escolhido, por dataset e variante.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.common import (
    STAGE_TECHNIQUES, STAGES, base_parser, load_runs, load_selection, require_data,
    tables_dir, to_booktabs,
)
from analysis.stats import sort_rows
from tlsel.techniques import technique_to_stages


def per_seed_table(runs: pd.DataFrame, sel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    stage_runs = runs[runs["technique"].isin(STAGE_TECHNIQUES)]
    f1 = stage_runs.pivot_table(index=["dataset", "scenario", "seed"], columns="technique",
                                values="test_f1_macro")
    rows, skipped = [], 0
    for _, s in sel.iterrows():
        key = (s["dataset"], s["scenario"], s["seed"])
        if key not in f1.index or f1.loc[key].isna().any() or len(f1.columns) < len(STAGE_TECHNIQUES):
            skipped += 1
            continue
        scores = f1.loc[key, list(STAGE_TECHNIQUES)].astype(float)
        chosen = s["selected_technique"]
        best = scores.max()
        rows.append({
            "dataset": s["dataset"], "scenario": s["scenario"], "seed": s["seed"],
            "variant": s["variant"], "selected_technique": chosen,
            "best_technique": scores.idxmax(),
            "hit": bool(scores[chosen] >= best),
            "rank": int(scores.rank(ascending=False, method="min")[chosen]),
            "regret": float(best - scores[chosen]),
            "f1_selected": float(scores[chosen]), "f1_best": float(best),
            "f1_stages_34": float(scores["stages_34"]), "f1_stages_12": float(scores["stages_12"]),
            "f1_random_expected": float(scores.mean()),
        })
    return pd.DataFrame(rows), skipped


def summary_table(per_seed: pd.DataFrame) -> pd.DataFrame:
    g = per_seed.groupby(["dataset", "scenario", "variant"])
    out = g.agg(n=("hit", "size"), hit_rate=("hit", "mean"), mean_rank=("rank", "mean"),
                mean_regret=("regret", "mean"), f1_selected=("f1_selected", "mean"),
                f1_best=("f1_best", "mean"), f1_stages_34=("f1_stages_34", "mean"),
                f1_stages_12=("f1_stages_12", "mean"),
                f1_random_expected=("f1_random_expected", "mean")).reset_index()
    return sort_rows(out)


def stage_frequency(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, variant), g in sel.groupby(["dataset", "variant"]):
        counts = {s: 0 for s in STAGES}
        for t in g["selected_technique"]:
            for s in technique_to_stages(t):
                counts[s] += 1
        rows.append({"dataset": dataset, "variant": variant, "n_selections": len(g), **counts})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    args = base_parser("python -m analysis.p2_metrics", __doc__.splitlines()[0]).parse_args(argv)
    root = Path(args.results_root)
    runs, sel = load_runs(root), load_selection(root)
    if not (require_data(sel, "seleção", root) and require_data(runs, "treinos principais", root)):
        return 0
    out = tables_dir(root)

    per_seed, skipped = per_seed_table(runs, sel)
    if skipped:
        print(f"Aviso: {skipped} medições ignoradas por falta de alguma das 6 combinações stages_*.")
    if per_seed.empty:
        print("Aviso: nenhuma medição com as 6 combinações completas.")
        return 0
    per_seed.to_csv(out / "p2_per_seed.csv", index=False)
    summary = summary_table(per_seed)
    summary.to_csv(out / "p2_summary.csv", index=False)
    to_booktabs(summary[["dataset", "scenario", "variant", "n", "hit_rate", "mean_rank",
                         "mean_regret", "f1_selected", "f1_best"]],
                out / "p2_summary.tex",
                caption="Seleção automática: taxa de acerto, posição média entre as 6 "
                        "combinações e regret médio de F1 macro.", label="tab:p2")
    freq = stage_frequency(sel)
    freq.to_csv(out / "p2_stage_frequency.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(summary.to_string(index=False, float_format="{:.3f}".format))
        print()
        print(freq.to_string(index=False))
    print(f"\nTabelas gravadas em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
