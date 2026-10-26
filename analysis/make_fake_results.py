"""Gera resultados fictícios plausíveis em results_fake/, cobrindo todo o plano.

Serve só para desenvolver e testar as análises antes dos treinos reais. Os números NÃO
são resultados do projeto e nunca devem ir para results/ (results_fake/ está no .gitignore).
Para os arquivos ficarem pequenos, o teste fictício do Flowers102 tem 10 imagens por classe.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision

from tlsel import config as C
from tlsel.cli.common import new_parser
from tlsel.models import build_model, count_parameters
from tlsel.planning import build_plan
from tlsel.results import (
    atomic_write_json, lr_search_json_path, run_json_path, run_preds_path, save_predictions,
    selection_json_path,
)
from tlsel.selection import select_technique
from tlsel.techniques import STAGES, get_technique
from tlsel.train import compute_metrics

# F1 macro "verdadeiro" de cada técnica no maior cenário de cada dataset.
BASE_F1 = {
    "flowers102": {"scratch": 0.32, "lp": 0.85, "ft": 0.84, "lpft": 0.87, "stages_12": 0.80,
                   "stages_13": 0.82, "stages_14": 0.85, "stages_23": 0.82, "stages_24": 0.85,
                   "stages_34": 0.86},
    "bloodmnist": {"scratch": 0.90, "lp": 0.80, "ft": 0.95, "lpft": 0.955, "stages_12": 0.945,
                   "stages_13": 0.935, "stages_14": 0.93, "stages_23": 0.93, "stages_24": 0.925,
                   "stages_34": 0.91},
}
# Queda no cenário com menos dados (o treino do zero sofre mais).
SCENARIO_SHIFT = {
    "flowers102": {"k5": -0.06, "k10": 0.0},
    "bloodmnist": {"frac10": -0.035, "frac100": 0.0},
}
SCRATCH_EXTRA_SHIFT = {"k5": -0.10, "frac10": -0.08}
NOISE_SD = {"scratch": 0.03, "ft": 0.015, "lpft": 0.008}
DEFAULT_NOISE_SD = 0.012
# Perfil médio dos escores da seleção por estágio (layer1..layer4).
STAGE_PROFILE = {"flowers102": [0.6, 0.8, 1.1, 1.5], "bloodmnist": [1.5, 1.3, 0.9, 0.8]}
TEST_COUNTS = {"flowers102": [10] * 102, "bloodmnist": [244, 624, 311, 579, 243, 284, 666, 470]}
N_TRAIN = {("flowers102", "k5"): 510, ("flowers102", "k10"): 1020,
           ("bloodmnist", "frac10"): 1196, ("bloodmnist", "frac100"): 11959}
N_VAL = {"flowers102": 1020, "bloodmnist": 1712}


class FakeWorld:
    """Guarda o gerador e as estruturas fixas (dificuldade por classe, pares confundidos)."""

    def __init__(self, cfg: dict, owners: dict, seed: int):
        self.cfg, self.owners = cfg, owners
        self.rng = np.random.default_rng(seed)
        self.difficulty, self.confusion = {}, {}
        for d, counts in TEST_COUNTS.items():
            n = len(counts)
            diff = self.rng.normal(0, 0.08, n)
            self.difficulty[d] = diff - diff.mean()
            pref = self.rng.dirichlet(np.full(n, 0.3), size=n)
            np.fill_diagonal(pref, 0)
            self.confusion[d] = pref / pref.sum(axis=1, keepdims=True)
        self.seed_effect = {}
        self.params = {}

    def n_params(self, dataset: str, technique: str) -> tuple[int, int]:
        key = (dataset, technique)
        if key not in self.params:
            model = build_model(get_technique(technique), C.dataset_cfg(self.cfg, dataset)["num_classes"],
                                use_pretrained=False)
            self.params[key] = count_parameters(model)
        return self.params[key]

    def target_f1(self, dataset, scenario, technique, seed) -> float:
        f1 = BASE_F1[dataset][technique] + SCENARIO_SHIFT[dataset][scenario]
        if technique == "scratch":
            f1 += SCRATCH_EXTRA_SHIFT.get(scenario, 0.0)
        # Componente comum a todas as técnicas na mesma (cenário, seed): comparação pareada.
        key = (dataset, scenario, seed)
        if key not in self.seed_effect:
            self.seed_effect[key] = self.rng.normal(0, 0.01)
        f1 += self.seed_effect[key] + self.rng.normal(0, NOISE_SD.get(technique, DEFAULT_NOISE_SD))
        return float(np.clip(f1, 0.02, 0.995))

    def predictions(self, dataset: str, target_acc: float):
        counts = TEST_COUNTS[dataset]
        n_classes = len(counts)
        y_true = np.repeat(np.arange(n_classes), counts)
        p_correct = np.clip(target_acc + self.difficulty[dataset][y_true], 0.02, 0.995)
        correct = self.rng.random(len(y_true)) < p_correct
        cum = self.confusion[dataset][y_true].cumsum(axis=1)
        wrong = np.minimum((self.rng.random(len(y_true))[:, None] > cum).sum(axis=1), n_classes - 1)
        y_pred = np.where(correct, y_true, wrong)
        logits = self.rng.normal(0, 1, (len(y_true), n_classes))
        logits[np.arange(len(y_true)), y_pred] += 3 + self.rng.gamma(2, 1, len(y_true))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return y_true, y_pred, probs / probs.sum(axis=1, keepdims=True)

    def run_record(self, dataset, scenario, technique, seed, lr, test_metrics, lp_lr=None) -> dict:
        tech = get_technique(technique)
        if tech.two_phase and lp_lr is None:
            lp_lr = C.lp_lr_grid(self.cfg)[1]
        max_epochs = C.scenario_cfg(self.cfg, dataset, scenario)["max_epochs"]
        patience = self.cfg["training"]["early_stopping_patience"]
        epochs_run = int(self.rng.integers(min(max_epochs, patience + 2), max_epochs + 1))
        best_epoch = max(1, epochs_run - patience) if epochs_run < max_epochs else int(
            self.rng.integers(max(1, max_epochs - patience), max_epochs + 1))
        trainable, total = self.n_params(dataset, technique)
        val_f1 = float(np.clip(test_metrics["f1_macro"] + self.rng.normal(0.005, 0.01), 0, 1))
        return {
            "owner": C.owner_of(self.owners, technique), "dataset": dataset, "scenario": scenario,
            "technique": technique, "trainable_modules": list(tech.trainable_modules),
            "seed": seed, "lr": lr,
            "lpft_lp_lr": float(lp_lr) if tech.two_phase else None,
            "lpft_lp_epochs": self.cfg["lpft"]["lp_epochs"] if tech.two_phase else None,
            "optimizer": "sgd", "batch_size": self.cfg["training"]["batch_size"],
            "max_epochs": max_epochs, "epochs_run": epochs_run, "best_epoch": best_epoch,
            "val_acc": float(np.clip(val_f1 + 0.01, 0, 1)), "val_f1_macro": val_f1,
            "test_acc": test_metrics["acc"], "test_f1_macro": test_metrics["f1_macro"],
            "n_trainable_params": trainable, "n_total_params": total,
            "train_time_s": round(float(self.rng.uniform(0.2, 1.0) * trainable / 1e4 + 60), 1),
            "n_train": N_TRAIN.get((dataset, scenario), 0), "n_val": N_VAL[dataset],
            "n_test": int(sum(TEST_COUNTS[dataset])), "device": "cuda",
            "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
            "git_commit": "fake", "config_hash": "fake", "timestamp": "2026-11-06T14:00:00-03:00",
        }


def generate(out: Path, seed: int = 2026, cfg: dict | None = None, owners: dict | None = None) -> int:
    cfg = cfg or C.load_config()
    owners = owners or C.load_owners()
    world = FakeWorld(cfg, owners, seed)
    rows = build_plan(cfg, owners, out)
    for r in rows:
        dataset, scenario, s = r["dataset"], r["scenario"], int(r["seed"])
        if r["kind"] == "train":
            technique = r["technique"]
            target = world.target_f1(dataset, scenario, technique, s)
            y_true, y_pred, probs = world.predictions(dataset, target + 0.01)
            metrics = compute_metrics(y_true, y_pred)
            lr = C.lr_grid(cfg, technique)[1]
            save_predictions(run_preds_path(out, dataset, scenario, technique, s), y_true, y_pred, probs)
            atomic_write_json(run_json_path(out, dataset, scenario, technique, s),
                              world.run_record(dataset, scenario, technique, s, lr, metrics))
        elif r["kind"] == "lr_search":
            technique, lr = r["technique"], float(r["lr_value"])
            stage = "lp_lr" if r["variant"] == "lp_lr" else "lr"
            grid = C.lp_lr_grid(cfg) if stage == "lp_lr" else C.lr_grid(cfg, technique)
            penalty = [0.05, 0.0, 0.08][grid.index(lr)]
            f1 = float(np.clip(world.target_f1(dataset, scenario, technique, s) - penalty, 0.01, 1))
            record = world.run_record(dataset, scenario, technique, s, lr,
                                      {"acc": f1 + 0.01, "f1_macro": f1},
                                      lp_lr=lr if stage == "lp_lr" else None)
            record["lr_search_stage"] = stage
            atomic_write_json(lr_search_json_path(out, dataset, technique, lr, stage=stage), record)
        else:
            variant = r["variant"]
            sigma, scale = (0.25, 0.01) if variant == "warmup" else (0.45, 0.025)
            profile = np.array(STAGE_PROFILE[dataset])
            values = profile * scale * np.exp(world.rng.normal(0, sigma, len(STAGES)))
            scores = {stage: float(v) for stage, v in zip(STAGES, values)}
            ranking, technique = select_technique(scores, cfg["selection"]["n_select"])
            warm = variant == "warmup"
            atomic_write_json(selection_json_path(out, dataset, scenario, variant, s), {
                "dataset": dataset, "scenario": scenario, "seed": s, "variant": variant,
                "scores": scores, "ranking": ranking, "selected_technique": technique,
                "warmup_epochs": cfg["selection"]["warmup_epochs"] if warm else 0,
                "warmup_lr": float(cfg["selection"]["warmup_lr"]) if warm else None,
                "n_batches": cfg["selection"]["n_batches"], "augment": cfg["selection"]["augment"],
                "device": "cuda", "git_commit": "fake", "timestamp": "2026-11-06T14:00:00-03:00",
            })
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    p = new_parser("python -m analysis.make_fake_results", __doc__.splitlines()[0])
    p.add_argument("--out", default="results_fake", help="Diretório de saída (padrão: results_fake).")
    p.add_argument("--seed", type=int, default=2026, help="Seed do gerador de dados fictícios.")
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.resolve() == C.results_root().resolve():
        p.error("Resultados fictícios não podem ser gravados no diretório de resultados reais.")
    n = generate(out, args.seed)
    print(f"{n} arquivos de resultado fictícios gravados em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
