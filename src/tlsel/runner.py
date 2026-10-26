"""Execução completa de um treino (principal ou da busca de LR): dados, modelo, treino,
avaliação e gravação dos resultados. Usado por todos os comandos da pasta cli/.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
import torchvision

from tlsel import config as C
from tlsel.data import build_loaders, build_splits
from tlsel.models import build_model, count_parameters
from tlsel.results import (
    atomic_write_json, load_json, lr_search_json_path, run_json_path, run_preds_path,
    save_predictions, validate_run_record,
)
from tlsel.techniques import get_technique
from tlsel.train import evaluate, fit
from tlsel.utils import config_hash, git_commit, resolve_device, set_seed, timestamp

# "train": treino principal. "lr_search": busca do LR principal (no lpft, o da fase 2).
# "lr_search_lp": etapa 1 da busca do lpft (só a fase 1, para escolher o lp_lr).
KINDS = ("train", "lr_search", "lr_search_lp")


def run_limits(cfg: dict, dataset: str, scenario: str, smoke: bool) -> tuple[int, int, int | None]:
    """Devolve (max_epochs, lp_epochs do lpft, max_batches) considerando o modo smoke."""
    max_epochs = C.scenario_cfg(cfg, dataset, scenario)["max_epochs"]
    lp_epochs = cfg["lpft"]["lp_epochs"]
    if not smoke:
        return max_epochs, lp_epochs, None
    s = cfg["smoke"]
    return min(max_epochs, s["max_epochs"]), min(lp_epochs, s["max_epochs"]), s["max_batches"]


def _smoke_fallback(cfg: dict, what: str, log: Callable[[str], None]) -> float:
    value = float(cfg["smoke"]["default_lr"])
    log(f"  [smoke] sem {what} definido; usando {value:g}.")
    return value


def resolve_lr(cfg: dict, technique: str, dataset: str, lr: float | None, smoke: bool,
               log: Callable[[str], None] = print) -> float:
    """LR explícito, ou o de configs/lr/<tecnica>.yaml, ou (só no smoke) o padrão do smoke."""
    if lr is not None:
        return float(lr)
    try:
        return C.load_lr(technique, dataset, C.lr_dir(smoke))
    except C.MissingLRError:
        if not smoke:
            raise
        return _smoke_fallback(cfg, f"LR para {technique}/{dataset}", log)


def resolve_lp_lr(cfg: dict, dataset: str, lp_lr: float | None, smoke: bool,
                  log: Callable[[str], None] = print) -> float:
    """lp_lr do lpft: explícito, ou o de configs/lr/lpft.yaml, ou (só no smoke) o padrão."""
    if lp_lr is not None:
        return float(lp_lr)
    try:
        return C.load_lp_lr(dataset, C.lr_dir(smoke))
    except C.MissingLRError:
        if not smoke:
            raise
        return _smoke_fallback(cfg, f"lp_lr para lpft/{dataset}", log)


def execute_run(
    cfg: dict, owners: dict, *, kind: str, dataset: str, scenario: str, technique: str,
    seed: int, lr: float | None = None, lp_lr: float | None = None, smoke: bool = False,
    force: bool = False, device: str | None = None, num_workers: int | None = None,
    save_checkpoint: bool = False, results_root: Path | None = None,
    data_root: Path | None = None, saver=None, log: Callable[[str], None] = print,
) -> dict:
    """Roda uma execução e grava o JSON (e, nos treinos principais, as predições).

    Se o JSON já existe e ``force`` é falso, a execução é pulada e o resultado gravado é
    devolvido. Com ``saver`` (um AutoSaver), os arquivos da execução são enviados ao GitHub
    assim que ela termina.
    """
    if kind not in KINDS:
        raise ValueError(f"kind inválido: {kind}")
    tech = get_technique(technique)
    root = Path(results_root) if results_root else C.results_root(smoke)
    if kind == "train":
        json_path = run_json_path(root, dataset, scenario, technique, seed)
    elif kind == "lr_search":
        if lr is None:
            raise ValueError("A busca de LR precisa de um valor de lr explícito.")
        json_path = lr_search_json_path(root, dataset, technique, lr)
    else:
        if not tech.two_phase or lp_lr is None:
            raise ValueError("A etapa 1 da busca só vale para o lpft e precisa de lp_lr explícito.")
        json_path = lr_search_json_path(root, dataset, technique, lp_lr, stage="lp_lr")

    tag = f"{kind} {dataset}/{scenario}/{technique}/seed{seed}"
    if json_path.exists() and not force:
        log(f"[pulando] {tag}: já concluída ({json_path}).")
        return load_json(json_path)

    phase1_only = kind == "lr_search_lp"
    if tech.two_phase:
        lp_lr = resolve_lp_lr(cfg, dataset, lp_lr, smoke, log)
    lr = lp_lr if phase1_only else resolve_lr(cfg, technique, dataset, lr, smoke, log)
    dcfg = C.dataset_cfg(cfg, dataset)
    tcfg = cfg["training"]
    max_epochs, lp_epochs, max_batches = run_limits(cfg, dataset, scenario, smoke)
    dev = resolve_device(device)
    use_amp = bool(tcfg["mixed_precision"]) and dev.type == "cuda"
    if num_workers is None:
        num_workers = cfg["smoke"]["num_workers"] if smoke else tcfg["num_workers"]
    lr_text = f"lp_lr={lp_lr:g}" if phase1_only else f"lr={lr:g}"
    log(f"[rodando] {tag}  {lr_text}  device={dev.type}")

    set_seed(seed)
    splits = build_splits(dataset, scenario, seed, cfg, data_root)
    loaders = build_loaders(splits, tcfg["batch_size"], seed, num_workers, dev.type == "cuda")
    model = build_model(tech, splits.num_classes, dcfg.get("use_pretrained_weights", True),
                        cfg["model"]["pretrained_weights"]).to(dev)

    common = dict(tcfg=tcfg, device=dev, use_amp=use_amp, max_batches=max_batches, log=log)
    start = time.perf_counter()
    if tech.two_phase:
        log(f"  fase 1 (só {', '.join(tech.phase1_modules)}): {lp_epochs} épocas, lp_lr={lp_lr:g}")
        result = fit(model, loaders["train"], None, lr=lp_lr, max_epochs=lp_epochs, **common)
        if not phase1_only:
            model.set_trainable_modules(tech.trainable_modules)
            log("  fase 2 (rede inteira)")
    if not phase1_only:
        result = fit(model, loaders["train"], loaders["val"], lr=lr, max_epochs=max_epochs,
                     patience=tcfg["early_stopping_patience"], **common)
    train_time = time.perf_counter() - start

    val = evaluate(model, loaders["val"], dev, use_amp, max_batches)
    test = evaluate(model, loaders["test"], dev, use_amp, max_batches)
    n_trainable, n_total = count_parameters(model)

    record = {
        "owner": C.owner_of(owners, technique),
        "dataset": dataset,
        "scenario": scenario,
        "technique": technique,
        "trainable_modules": list(tech.phase1_modules if phase1_only else tech.trainable_modules),
        "seed": seed,
        "lr": lr,
        "lpft_lp_lr": lp_lr if tech.two_phase else None,
        "lpft_lp_epochs": lp_epochs if tech.two_phase else None,
        "optimizer": tcfg["optimizer"],
        "batch_size": tcfg["batch_size"],
        "max_epochs": lp_epochs if phase1_only else max_epochs,
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "val_acc": val["acc"],
        "val_f1_macro": val["f1_macro"],
        "test_acc": test["acc"],
        "test_f1_macro": test["f1_macro"],
        "n_trainable_params": n_trainable,
        "n_total_params": n_total,
        "train_time_s": round(train_time, 2),
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "device": dev.type,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "git_commit": git_commit(),
        "config_hash": config_hash(cfg),
        "timestamp": timestamp(),
    }
    if kind != "train":
        record["lr_search_stage"] = "lp_lr" if phase1_only else "lr"
    validate_run_record(record)

    if save_checkpoint:
        ckpt = C.checkpoint_root() / kind / dataset / scenario / technique / f"seed{seed}_lr{lr:g}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.net.state_dict(), ckpt)
        log(f"  checkpoint salvo em {ckpt}")
    saved = []
    if kind == "train":
        preds_path = run_preds_path(root, dataset, scenario, technique, seed)
        save_predictions(preds_path, test["y_true"], test["y_pred"], test["probs"])
        saved.append(preds_path)
    atomic_write_json(json_path, record)  # por último: marca a execução como concluída
    saved.append(json_path)
    log(f"[ok] {tag}  val_f1={val['f1_macro']:.4f}  test_f1={test['f1_macro']:.4f}  "
        f"({train_time:.1f}s)")
    if saver is not None:
        saver.save(saved, f"resultados: pessoa {record['owner']}, {tag}")
    return record
