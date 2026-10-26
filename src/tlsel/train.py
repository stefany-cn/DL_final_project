"""Loop de treino, early stopping e avaliação."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn


@dataclass
class FitResult:
    epochs_run: int
    best_epoch: int
    best_val_f1: float | None
    history: list[dict] = field(default_factory=list)


def make_optimizer(model: nn.Module, lr: float, tcfg: dict) -> torch.optim.Optimizer:
    """SGD apenas com os parâmetros treináveis."""
    if tcfg["optimizer"] != "sgd":
        raise ValueError(f"Otimizador não suportado: {tcfg['optimizer']}")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("O modelo não tem parâmetros treináveis.")
    return torch.optim.SGD(params, lr=lr, momentum=tcfg["momentum"],
                           weight_decay=tcfg["weight_decay"])


def make_scheduler(optimizer, tcfg: dict, max_epochs: int):
    if tcfg["scheduler"] != "cosine":
        raise ValueError(f"Agendador não suportado: {tcfg['scheduler']}")
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))


def train_one_epoch(
    model: nn.Module, loader, optimizer, scaler, device: torch.device,
    use_amp: bool, max_batches: int | None = None,
) -> float:
    """Uma época de treino; devolve a perda média."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predict(
    model: nn.Module, loader, device: torch.device, use_amp: bool,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devolve (y_true, y_pred, probs) na ordem do loader."""
    model.eval()
    ys, probs = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    p = np.concatenate(probs)
    return y_true, p.argmax(axis=1), p


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate(model, loader, device, use_amp, max_batches=None) -> dict:
    y_true, y_pred, probs = predict(model, loader, device, use_amp, max_batches)
    return {**compute_metrics(y_true, y_pred), "y_true": y_true, "y_pred": y_pred, "probs": probs}


def fit(
    model: nn.Module, train_loader, val_loader, *, lr: float, max_epochs: int, tcfg: dict,
    device: torch.device, use_amp: bool, patience: int | None = None,
    max_batches: int | None = None, log: Callable[[str], None] | None = None,
) -> FitResult:
    """Treina com SGD + cosine annealing.

    Com ``val_loader``, avalia o F1 macro na validação a cada época, guarda os melhores
    pesos, para após ``patience`` épocas sem melhora (se ``patience`` não for None) e
    restaura os melhores pesos no fim. Sem ``val_loader``, treina todas as épocas.
    """
    optimizer = make_optimizer(model, lr, tcfg)
    scheduler = make_scheduler(optimizer, tcfg, max_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_f1, best_epoch, best_state = None, max_epochs, None
    history = []
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp, max_batches)
        scheduler.step()
        entry = {"epoch": epoch, "train_loss": loss}
        if val_loader is not None:
            metrics = evaluate(model, val_loader, device, use_amp, max_batches)
            entry.update(val_acc=metrics["acc"], val_f1_macro=metrics["f1_macro"])
            if best_f1 is None or metrics["f1_macro"] > best_f1:
                best_f1, best_epoch = metrics["f1_macro"], epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        history.append(entry)
        if log:
            msg = f"  época {epoch}/{max_epochs}  perda={loss:.4f}"
            if "val_f1_macro" in entry:
                msg += f"  val_f1={entry['val_f1_macro']:.4f}  val_acc={entry['val_acc']:.4f}"
            log(msg)
        if patience is not None and best_f1 is not None and epoch - best_epoch >= patience:
            if log:
                log(f"  early stopping: {patience} épocas sem melhora (melhor época: {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(epochs_run=epoch, best_epoch=best_epoch, best_val_f1=best_f1, history=history)
