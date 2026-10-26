"""Análise de erros a partir dos arquivos _preds.npz.

Para lp, ft, lpft, a melhor combinação stages_* (maior F1 médio no cenário) e a escolha
automática (variante warmup), em cada dataset e cenário:
- matriz de confusão normalizada por linha, média entre seeds (figura errors_cm_<dataset>_<cenario>);
- F1 por classe (tables/errors_per_class_f1.csv);
- os 5 pares de classes mais confundidos por dataset (tables/errors_top_confusions.csv).
No Flowers102 (102 classes), a figura mostra só as 15 classes de pior F1.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from analysis.common import (
    BLOODMNIST_CLASSES, DATASET_LABELS, STAGE_TECHNIQUES, base_parser, load_runs,
    load_selection, require_data, save_figure, scenario_order, setup_matplotlib, tables_dir,
)
from tlsel.config import load_config
from tlsel.results import load_predictions

BASE_METHODS = ("lp", "ft", "lpft")
METHOD_LABELS = {"lp": "LP", "ft": "FT", "lpft": "LP-FT", "best_stages": "Melhor combinação",
                 "auto": "Seleção automática"}
MAX_CLASSES_FULL = 20   # acima disso, a figura mostra só as piores classes
N_WORST = 15
N_TOP_PAIRS = 5


def class_names(dataset: str, n: int) -> list[str]:
    if dataset == "bloodmnist" and n == len(BLOODMNIST_CLASSES):
        return BLOODMNIST_CLASSES
    return [str(i) for i in range(n)]


def method_pred_files(runs: pd.DataFrame, sel: pd.DataFrame, dataset: str, scenario: str) -> dict:
    """{método: (técnica usada, [arquivos _preds.npz, um por seed])}."""
    g = runs[(runs.dataset == dataset) & (runs.scenario == scenario)]
    out = {}
    for t in BASE_METHODS:
        files = g.loc[g.technique == t, "preds_path"].tolist()
        if files:
            out[t] = (t, files)
    stages = g[g.technique.isin(STAGE_TECHNIQUES)]
    if not stages.empty:
        best = stages.groupby("technique")["test_f1_macro"].mean().idxmax()
        out["best_stages"] = (best, stages.loc[stages.technique == best, "preds_path"].tolist())
    if not sel.empty:
        s = sel[(sel.dataset == dataset) & (sel.scenario == scenario) & (sel.variant == "warmup")]
        merged = s.merge(g, left_on=["seed", "selected_technique"], right_on=["seed", "technique"])
        if not merged.empty:
            out["auto"] = ("por seed", merged["preds_path"].tolist())
    return out


def mean_confusion_and_f1(files: list[str], n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    cms, f1s = [], []
    labels = np.arange(n_classes)
    for f in files:
        p = load_predictions(Path(f))
        cm = confusion_matrix(p["y_true"], p["y_pred"], labels=labels).astype(float)
        cms.append(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1))
        f1s.append(f1_score(p["y_true"], p["y_pred"], labels=labels, average=None, zero_division=0))
    return np.mean(cms, axis=0), np.mean(f1s, axis=0)


def plot_confusions(dataset, scenario, results, n_classes, out):
    names = class_names(dataset, n_classes)
    if n_classes > MAX_CLASSES_FULL:
        mean_f1 = np.mean([f1 for _, _, f1 in results.values()], axis=0)
        idx = np.argsort(mean_f1)[:N_WORST]
        suffix = f" ({N_WORST} classes de pior F1)"
    else:
        idx = np.arange(n_classes)
        suffix = ""
    k = len(results)
    fig, axes = plt.subplots(1, k, figsize=(2.3 * k, 2.6), squeeze=False)
    for ax, (method, (technique, cm, _)) in zip(axes[0], results.items()):
        sub = cm[np.ix_(idx, idx)]
        ax.imshow(sub, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{METHOD_LABELS[method]}\n({technique})", fontsize=7)
        ticks = [names[i] for i in idx]
        ax.set_xticks(range(len(idx)), ticks, rotation=90, fontsize=5)
        ax.set_yticks(range(len(idx)), ticks, fontsize=5)
        ax.grid(False)
    axes[0][0].set_ylabel("Classe verdadeira")
    fig.suptitle(f"{DATASET_LABELS.get(dataset, dataset)} {scenario}{suffix}", fontsize=8)
    fig.supxlabel("Classe predita", fontsize=7)
    fig.tight_layout()
    save_figure(fig, out, f"errors_cm_{dataset}_{scenario}")


def main(argv: list[str] | None = None) -> int:
    args = base_parser("python -m analysis.errors", __doc__.splitlines()[0], with_out=True).parse_args(argv)
    root, out = Path(args.results_root), Path(args.out)
    runs, sel = load_runs(root), load_selection(root)
    if not require_data(runs, "treinos principais", root):
        return 0
    runs = runs[runs["preds_path"].map(lambda p: Path(p).exists())]
    cfg = load_config()
    setup_matplotlib()

    per_class_rows, pair_rows = [], []
    for dataset, scenarios in scenario_order(cfg).items():
        n_classes = cfg["datasets"][dataset]["num_classes"]
        names = class_names(dataset, n_classes)
        dataset_cms = []
        for scenario in scenarios:
            files = method_pred_files(runs, sel, dataset, scenario)
            if not files:
                continue
            results = {}
            for method, (technique, paths) in files.items():
                cm, f1 = mean_confusion_and_f1(paths, n_classes)
                results[method] = (technique, cm, f1)
                dataset_cms.append(cm)
                per_class_rows += [{"dataset": dataset, "scenario": scenario, "method": method,
                                    "technique": technique, "class": names[c], "f1": f1[c]}
                                   for c in range(n_classes)]
            plot_confusions(dataset, scenario, results, n_classes, out)
        if dataset_cms:
            # Pares mais confundidos: média sobre cenários e métodos, sem a diagonal.
            cm = np.mean(dataset_cms, axis=0)
            np.fill_diagonal(cm, 0)
            flat = np.argsort(cm, axis=None)[::-1][:N_TOP_PAIRS]
            for rank, f in enumerate(flat, 1):
                i, j = np.unravel_index(f, cm.shape)
                pair_rows.append({"dataset": dataset, "rank": rank, "true_class": names[i],
                                  "pred_class": names[j], "mean_rate": cm[i, j]})

    tables = tables_dir(root)
    pd.DataFrame(per_class_rows).to_csv(tables / "errors_per_class_f1.csv", index=False)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(tables / "errors_top_confusions.csv", index=False)
    if not pairs.empty:
        print(pairs.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nTabelas gravadas em {tables}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
