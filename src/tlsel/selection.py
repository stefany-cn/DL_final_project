"""Seleção automática de blocos pela norma relativa do gradiente.

Para um (dataset, cenário, seed), mede um escore por estágio residual e escolhe os
``n_select`` estágios de maior escore. Nada é treinado além da cabeça de aquecimento.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import nn

from tlsel import config as C
from tlsel.data import TransformSubset, build_splits, build_transform, make_loader
from tlsel.models import TransferResNet, build_model
from tlsel.results import atomic_write_json, load_json, selection_json_path, validate_selection_record
from tlsel.techniques import HEAD, MODULE_NAMES, STAGES, get_technique, stages_to_technique
from tlsel.train import fit
from tlsel.utils import git_commit, resolve_device, set_seed, timestamp

VARIANTS = ("warmup", "random_head")


def stage_gradient_scores(
    model: TransferResNet, loader, device: torch.device, n_batches: int,
    stages: tuple[str, ...] | list[str] = STAGES,
) -> dict[str, float]:
    """Norma relativa do gradiente por estágio, média sobre ``n_batches`` batches.

    Para cada batch: ||gradiente dos parâmetros do estágio||_2 / ||pesos do estágio||_2.
    A rede fica em modo eval() (as estatísticas da BatchNorm não mudam) e todos os
    parâmetros recebem gradiente.
    """
    model.set_trainable_modules(MODULE_NAMES)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    sums = {s: 0.0 for s in stages}
    count = 0
    for x, y in loader:
        if count >= n_batches:
            break
        model.zero_grad(set_to_none=True)
        loss = criterion(model(x.to(device)), y.to(device))
        loss.backward()
        for s in stages:
            params = list(model.stage(s).parameters())
            grad_sq = sum(p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None)
            weight_sq = sum(p.detach().float().pow(2).sum() for p in params)
            sums[s] += (torch.sqrt(grad_sq) / torch.sqrt(weight_sq)).item()
        count += 1
    model.zero_grad(set_to_none=True)
    if count == 0:
        raise ValueError("Nenhum batch disponível para medir o gradiente.")
    return {s: sums[s] / count for s in stages}


def rank_stages(scores: dict[str, float]) -> list[str]:
    """Estágios do maior para o menor escore (empates mantêm a ordem dos estágios)."""
    order = list(scores)
    return sorted(order, key=lambda s: (-scores[s], order.index(s)))


def select_technique(scores: dict[str, float], n_select: int = 2) -> tuple[list[str], str]:
    ranking = rank_stages(scores)
    return ranking, stages_to_technique(ranking[:n_select])


def run_selection(
    cfg: dict, *, dataset: str, scenario: str, seed: int, variant: str,
    smoke: bool = False, force: bool = False, device: str | None = None,
    num_workers: int | None = None, results_root: Path | None = None,
    data_root: Path | None = None, saver=None, log: Callable[[str], None] = print,
) -> dict:
    """Roda a seleção de uma variante ("warmup" ou "random_head") e grava o JSON.

    Com ``saver`` (um AutoSaver), o JSON é enviado ao GitHub assim que a medição termina.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Variante desconhecida: '{variant}'. Opções: {', '.join(VARIANTS)}.")
    root = Path(results_root) if results_root else C.results_root(smoke)
    path = selection_json_path(root, dataset, scenario, variant, seed)
    tag = f"seleção {dataset}/{scenario}/{variant}/seed{seed}"
    if path.exists() and not force:
        log(f"[pulando] {tag}: já concluída ({path}).")
        return load_json(path)

    scfg = cfg["selection"]
    tcfg = cfg["training"]
    dcfg = C.dataset_cfg(cfg, dataset)
    warmup_epochs = scfg["warmup_epochs"]
    n_batches = scfg["n_batches"]
    max_batches = None
    if smoke:
        warmup_epochs = min(warmup_epochs, cfg["smoke"]["selection_warmup_epochs"])
        n_batches = min(n_batches, cfg["smoke"]["selection_n_batches"])
        max_batches = cfg["smoke"]["max_batches"]
    if num_workers is None:
        num_workers = cfg["smoke"]["num_workers"] if smoke else tcfg["num_workers"]
    dev = resolve_device(device)
    use_amp = bool(tcfg["mixed_precision"]) and dev.type == "cuda"
    pin = dev.type == "cuda"
    log(f"[rodando] {tag}  device={dev.type}")

    set_seed(seed)
    splits = build_splits(dataset, scenario, seed, cfg, data_root, train_augment=True)
    # Modelo pré-treinado com cabeça nova; começa só com a cabeça treinável.
    model = build_model(get_technique("lp"), splits.num_classes,
                        dcfg.get("use_pretrained_weights", True),
                        cfg["model"]["pretrained_weights"]).to(dev)

    if variant == "warmup":
        log(f"  aquecimento da cabeça: {warmup_epochs} épocas, lr={scfg['warmup_lr']:g}")
        model.set_trainable_modules((HEAD,))
        warm_loader = make_loader(splits.train, tcfg["batch_size"], True, seed, num_workers, pin)
        fit(model, warm_loader, None, lr=float(scfg["warmup_lr"]), max_epochs=warmup_epochs,
            tcfg=tcfg, device=dev, use_amp=use_amp, max_batches=max_batches, log=log)

    measure_ds = TransformSubset(splits.train.base, splits.train.indices,
                                 build_transform(cfg, train=bool(scfg["augment"])))
    measure_loader = make_loader(measure_ds, tcfg["batch_size"], True, seed, num_workers, pin)
    scores = stage_gradient_scores(model, measure_loader, dev, n_batches, tuple(scfg["stages"]))
    ranking, technique = select_technique(scores, scfg["n_select"])

    record = {
        "dataset": dataset,
        "scenario": scenario,
        "seed": seed,
        "variant": variant,
        "scores": scores,
        "ranking": ranking,
        "selected_technique": technique,
        "warmup_epochs": warmup_epochs if variant == "warmup" else 0,
        "warmup_lr": float(scfg["warmup_lr"]) if variant == "warmup" else None,
        "n_batches": n_batches,
        "augment": bool(scfg["augment"]),
        "device": dev.type,
        "git_commit": git_commit(),
        "timestamp": timestamp(),
    }
    validate_selection_record(record)
    atomic_write_json(path, record)
    log(f"[ok] {tag}  ranking={ranking}  escolhida={technique}")
    if saver is not None:
        saver.save([path], f"resultados: {tag}")
    return record
