"""Gráficos do artigo (PDF e PNG).

1. fig1_f1_vs_data: F1 macro no teste por quantidade de dados, uma curva por técnica.
2. fig2_f1_vs_params: F1 macro em função do número de parâmetros treináveis (escala log).
3. fig3_seed_std: desvio padrão entre seeds por técnica e cenário (H2).
4. fig4_selection_scores: escores médios da seleção por estágio (warmup e random_head).
5. fig5_stage_combinations: F1 das 6 combinações por cenário, com a escolha da seleção.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import (
    DATASET_LABELS, STAGE_TECHNIQUES, STAGES, TECHNIQUE_COLORS, TECHNIQUE_LABELS, TECHNIQUES,
    VARIANT_COLORS, VARIANT_LABELS, base_parser, load_runs, load_selection, require_data,
    save_figure, scenario_order, selection_with_f1, setup_matplotlib,
)


def _agg(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.groupby(["dataset", "scenario", "technique"]).agg(
        f1_mean=("test_f1_macro", "mean"), f1_std=("test_f1_macro", "std"),
        n_train=("n_train", "mean"), params=("n_trainable_params", "first"),
    ).reset_index()


def _scenario_panels(runs: pd.DataFrame) -> list[tuple[str, str]]:
    present = set(zip(runs["dataset"], runs["scenario"]))
    return [(d, s) for d, scs in scenario_order().items() for s in scs if (d, s) in present]


def _technique_legend(fig, techniques, ncol=5):
    handles = [plt.Line2D([], [], color=TECHNIQUE_COLORS[t], marker="o", lw=1.2,
                          label=TECHNIQUE_LABELS[t]) for t in techniques]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, -0.02))


def fig_f1_vs_data(runs, out):
    agg = _agg(runs)
    datasets = [d for d in scenario_order() if d in set(agg["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7, 2.8), squeeze=False)
    techniques = [t for t in TECHNIQUES if t in set(agg["technique"])]
    for ax, dataset in zip(axes[0], datasets):
        scenarios = [s for s in scenario_order()[dataset] if s in set(agg.loc[agg.dataset == dataset, "scenario"])]
        x = np.arange(len(scenarios))
        for i, t in enumerate(techniques):
            g = agg[(agg.dataset == dataset) & (agg.technique == t)].set_index("scenario").reindex(scenarios)
            jitter = (i - len(techniques) / 2) * 0.015
            ax.errorbar(x + jitter, g["f1_mean"], yerr=g["f1_std"], color=TECHNIQUE_COLORS[t],
                        marker="o", ms=3, lw=1.2, capsize=2)
        n_train = agg[agg.dataset == dataset].groupby("scenario")["n_train"].mean()
        ax.set_xticks(x, [f"{s}\n(n={int(n_train[s])})" for s in scenarios])
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_ylabel("F1 macro (teste)")
    _technique_legend(fig, techniques)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(fig, out, "fig1_f1_vs_data")


def fig_f1_vs_params(runs, out):
    agg = _agg(runs)
    panels = _scenario_panels(runs)
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.6), squeeze=False, sharey=False)
    techniques = [t for t in TECHNIQUES if t in set(agg["technique"])]
    for ax, (dataset, scenario) in zip(axes[0], panels):
        g = agg[(agg.dataset == dataset) & (agg.scenario == scenario)]
        for _, r in g.iterrows():
            ax.errorbar(r["params"], r["f1_mean"], yerr=r["f1_std"], color=TECHNIQUE_COLORS[r["technique"]],
                        marker="o", ms=4, capsize=2)
        ax.set_xscale("log")
        ax.set_title(f"{DATASET_LABELS.get(dataset, dataset)} {scenario}")
        ax.set_xlabel("Parâmetros treináveis")
    axes[0][0].set_ylabel("F1 macro (teste)")
    _technique_legend(fig, techniques)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save_figure(fig, out, "fig2_f1_vs_params")


def fig_seed_std(runs, out):
    agg = _agg(runs)
    panels = _scenario_panels(runs)
    techniques = [t for t in TECHNIQUES if t in set(agg["technique"])]
    mat = np.full((len(techniques), len(panels)), np.nan)
    for j, (d, s) in enumerate(panels):
        g = agg[(agg.dataset == d) & (agg.scenario == s)].set_index("technique")
        for i, t in enumerate(techniques):
            if t in g.index:
                mat[i, j] = g.loc[t, "f1_std"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > np.nanmax(mat) * 0.6 else "black")
    ax.set_xticks(range(len(panels)), [f"{DATASET_LABELS.get(d, d)}\n{s}" for d, s in panels], fontsize=7)
    ax.set_yticks(range(len(techniques)), [TECHNIQUE_LABELS[t] for t in techniques])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Desvio padrão do F1 macro")
    ax.set_title("Variação entre seeds")
    save_figure(fig, out, "fig3_seed_std")


def fig_selection_scores(sel, out):
    variants = [v for v in VARIANT_LABELS if v in set(sel["variant"])]
    panels = [(d, s) for d, scs in scenario_order().items() for s in scs
              if ((sel.dataset == d) & (sel.scenario == s)).any()]
    cols = [f"score_{s}" for s in STAGES]
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants), 2.6), squeeze=False)
    for ax, variant in zip(axes[0], variants):
        mean = np.array([sel[(sel.variant == variant) & (sel.dataset == d) & (sel.scenario == s)][cols].mean().values
                         for d, s in panels])
        # Cor normalizada por linha (as escalas mudam entre datasets); o texto mostra o valor bruto.
        norm = mean / mean.max(axis=1, keepdims=True)
        ax.imshow(norm, cmap="viridis", aspect="auto", vmin=0, vmax=1)
        for i in range(mean.shape[0]):
            for j in range(mean.shape[1]):
                ax.text(j, i, f"{mean[i, j]:.2g}", ha="center", va="center", fontsize=6,
                        color="black" if norm[i, j] > 0.6 else "white")
        ax.set_xticks(range(len(STAGES)), [s.replace("layer", "E") for s in STAGES])
        ax.set_yticks(range(len(panels)), [f"{DATASET_LABELS.get(d, d)} {s}" for d, s in panels])
        ax.set_title(VARIANT_LABELS[variant])
        ax.grid(False)
    fig.tight_layout()
    save_figure(fig, out, "fig4_selection_scores")


def fig_stage_combinations(runs, sel, out):
    stage_runs = runs[runs["technique"].isin(STAGE_TECHNIQUES)]
    panels = _scenario_panels(stage_runs)
    sel_f1 = selection_with_f1(runs, sel) if not sel.empty else pd.DataFrame()
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.8), squeeze=False)
    x = np.arange(len(STAGE_TECHNIQUES))
    references = ("stages_34", "stages_12")
    for ax, (d, s) in zip(axes[0], panels):
        g = stage_runs[(stage_runs.dataset == d) & (stage_runs.scenario == s)]
        stats = g.groupby("technique")["test_f1_macro"].agg(["mean", "std"]).reindex(STAGE_TECHNIQUES)
        for i, t in enumerate(STAGE_TECHNIQUES):
            is_ref = t in references
            ax.bar(i, stats.loc[t, "mean"], yerr=stats.loc[t, "std"], capsize=2,
                   color=TECHNIQUE_COLORS[t], alpha=1.0 if is_ref else 0.45,
                   edgecolor="black" if is_ref else "none", hatch="//" if is_ref else None, lw=0.6)
        if not sel_f1.empty:
            sub = sel_f1[(sel_f1.dataset == d) & (sel_f1.scenario == s)]
            for variant, color in VARIANT_COLORS.items():
                v = sub[sub.variant == variant]
                if v.empty:
                    continue
                ax.axhline(v["test_f1_macro"].mean(), color=color, lw=1,
                           ls="-" if variant == "warmup" else "--")
            # Quantas seeds escolheram cada combinação (A: aquecimento, R: cabeça aleatória).
            top = np.nanmax(stats["mean"] + stats["std"].fillna(0))
            for i, t in enumerate(STAGE_TECHNIQUES):
                na = int(((sub.variant == "warmup") & (sub.selected_technique == t)).sum())
                nr = int(((sub.variant == "random_head") & (sub.selected_technique == t)).sum())
                if na or nr:
                    ax.text(i, top, f"A{na}\nR{nr}", ha="center", va="bottom", fontsize=5)
        lo = np.nanmin(stats["mean"] - stats["std"].fillna(0))
        ax.set_ylim(max(0, lo - 0.05), None)
        ax.set_xticks(x, [TECHNIQUE_LABELS[t] for t in STAGE_TECHNIQUES], rotation=60, fontsize=6)
        ax.set_title(f"{DATASET_LABELS.get(d, d)} {s}")
    axes[0][0].set_ylabel("F1 macro (teste)")
    handles = [plt.Line2D([], [], color=VARIANT_COLORS["warmup"], lw=1, label=VARIANT_LABELS["warmup"]),
               plt.Line2D([], [], color=VARIANT_COLORS["random_head"], lw=1, ls="--",
                          label=VARIANT_LABELS["random_head"]),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="//",
                             label="Referências manuais (E3+E4, E1+E2)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_figure(fig, out, "fig5_stage_combinations")


def main(argv: list[str] | None = None) -> int:
    args = base_parser("python -m analysis.plots", __doc__.splitlines()[0], with_out=True).parse_args(argv)
    root, out = Path(args.results_root), Path(args.out)
    runs, sel = load_runs(root), load_selection(root)
    setup_matplotlib()
    if require_data(runs, "treinos principais", root):
        fig_f1_vs_data(runs, out)
        fig_f1_vs_params(runs, out)
        fig_seed_std(runs, out)
        if runs["technique"].isin(STAGE_TECHNIQUES).any():
            fig_stage_combinations(runs, sel, out)
    if not sel.empty:
        fig_selection_scores(sel, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
