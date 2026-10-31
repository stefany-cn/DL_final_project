"""Datasets, amostragem por seed, transformações e DataLoaders.

As funções de amostragem (``per_class_split_indices`` e ``stratified_fraction_indices``)
trabalham apenas com vetores de rótulos, para poderem ser testadas sem download.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import sys 
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms as T

from tlsel.config import data_root as default_data_root
from tlsel.config import dataset_cfg, scenario_cfg
from tlsel.utils import make_generator, seed_worker


# ---------------------------------------------------------------------------
# Transformações
# ---------------------------------------------------------------------------

def build_transform(cfg: dict, train: bool) -> T.Compose:
    """Transformações de treino (com augmentation) ou de validação/teste."""
    tcfg = cfg["transforms"]
    norm = cfg["normalization"]
    if train:
        steps = [T.RandomResizedCrop(tcfg["image_size"], scale=tuple(tcfg["train_crop_scale"]))]
        if tcfg.get("horizontal_flip", True):
            steps.append(T.RandomHorizontalFlip())
    else:
        steps = [T.Resize(tcfg["resize_size"]), T.CenterCrop(tcfg["image_size"])]
    steps += [T.ToTensor(), T.Normalize(mean=norm["mean"], std=norm["std"])]
    return T.Compose(steps)


def denormalize(images: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Desfaz a normalização do ImageNet (útil para visualizar imagens)."""
    mean = torch.tensor(cfg["normalization"]["mean"]).view(-1, 1, 1)
    std = torch.tensor(cfg["normalization"]["std"]).view(-1, 1, 1)
    return (images * std + mean).clamp(0, 1)


# ---------------------------------------------------------------------------
# Amostragem por seed (só índices e rótulos)
# ---------------------------------------------------------------------------

def per_class_split_indices(
    labels: np.ndarray, seed: int, pool_train_per_class: int, train_per_class: int
) -> tuple[np.ndarray, np.ndarray]:
    """Divide um conjunto (treino + validação oficiais) em treino e validação, por classe.

    Em cada classe, os índices são embaralhados com a seed; os ``pool_train_per_class``
    primeiros formam o treino completo e o restante forma a validação. O cenário usa só os
    ``train_per_class`` primeiros do treino, de modo que, na mesma seed, um cenário menor é
    sempre subconjunto de um maior (k5 dentro de k10) e a validação é a mesma.
    """
    labels = np.asarray(labels)
    if train_per_class > pool_train_per_class:
        raise ValueError("train_per_class não pode ser maior que pool_train_per_class.")
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        perm = rng.permutation(np.flatnonzero(labels == c))
        if len(perm) <= pool_train_per_class:
            raise ValueError(f"A classe {c} tem só {len(perm)} imagens; não sobra validação.")
        train.extend(perm[:train_per_class])
        val.extend(perm[pool_train_per_class:])
    return np.sort(np.array(train, dtype=np.int64)), np.sort(np.array(val, dtype=np.int64))


def stratified_fraction_indices(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Amostra estratificada por classe com a fração pedida (pelo menos 1 imagem por classe)."""
    labels = np.asarray(labels)
    if not 0 < fraction <= 1:
        raise ValueError("fraction deve estar em (0, 1].")
    if fraction == 1.0:
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n = max(1, int(round(fraction * len(idx))))
        chosen.extend(rng.permutation(idx)[:n])
    return np.sort(np.array(chosen, dtype=np.int64))


def scenario_indices(
    dcfg: dict, scfg: dict, pool_labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Índices de treino (e de validação, quando ela sai do mesmo conjunto) de um cenário."""
    if dcfg["sampling"] == "pool_per_class":
        return per_class_split_indices(
            pool_labels, seed, dcfg["pool_train_per_class"], scfg["train_per_class"]
        )
    if dcfg["sampling"] == "fraction":
        return stratified_fraction_indices(pool_labels, scfg["fraction"], seed), None
    raise ValueError(f"Tipo de amostragem desconhecido: {dcfg['sampling']}")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def _to_int_label(y) -> int:
    # O MedMNIST devolve rótulos com formato (1,); os demais, inteiros.
    return int(np.asarray(y).reshape(-1)[0])


class TransformSubset(Dataset):
    """Subconjunto de um dataset base (que devolve imagens PIL) com uma transformação."""

    def __init__(self, base: Dataset, indices: np.ndarray, transform=None):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, y = self.base[int(self.indices[i])]
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, _to_int_label(y)


class FakeImageDataset(Dataset):
    """Dataset sintético e determinístico: imagens com uma cor média por classe e ruído.

    O rótulo da amostra ``i`` é ``i % num_classes``, então as classes ficam balanceadas.
    """

    def __init__(self, n: int, num_classes: int, image_size: int, offset: int = 0):
        self.n = n
        self.num_classes = num_classes
        self.image_size = image_size
        self.offset = offset
        self.class_colors = np.random.default_rng(12345).uniform(40, 215, size=(num_classes, 3))

    @property
    def labels(self) -> np.ndarray:
        return np.arange(self.n, dtype=np.int64) % self.num_classes

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        label = i % self.num_classes
        rng = np.random.default_rng(self.offset + i)
        noise = rng.normal(0, 40, size=(self.image_size, self.image_size, 3))
        img = np.clip(self.class_colors[label] + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(img), label


@dataclass
class BaseSplits:
    """Conjuntos oficiais de um dataset, sem transformação."""
    pool: Dataset                 # de onde sai o treino (e a validação, no Flowers102)
    pool_labels: np.ndarray
    val: Dataset | None           # validação oficial (None quando sai do pool)
    val_labels: np.ndarray | None
    test: Dataset
    test_labels: np.ndarray


_BASE_CACHE: dict[tuple, BaseSplits] = {}


def _load_flowers102(root: Path) -> BaseSplits:
    from torchvision.datasets import Flowers102

    train = Flowers102(str(root), split="train", download=True)
    val = Flowers102(str(root), split="val", download=True)
    test = Flowers102(str(root), split="test", download=True)
    # O torchvision guarda os rótulos em `_labels`; ler daí evita abrir todas as imagens.
    pool_labels = np.concatenate([np.asarray(train._labels), np.asarray(val._labels)])
    return BaseSplits(
        pool=ConcatDataset([train, val]), pool_labels=pool_labels.astype(np.int64),
        val=None, val_labels=None,
        test=test, test_labels=np.asarray(test._labels, dtype=np.int64),
    )


def _load_bloodmnist(root: Path, size: int) -> BaseSplits:
    import medmnist

    root.mkdir(parents=True, exist_ok=True)
    splits = {
        s: medmnist.BloodMNIST(split=s, size=size, download=True, root=str(root))
        for s in ("train", "val", "test")
    }
    labels = {s: np.asarray(ds.labels).reshape(-1).astype(np.int64) for s, ds in splits.items()}
    return BaseSplits(
        pool=splits["train"], pool_labels=labels["train"],
        val=splits["val"], val_labels=labels["val"],
        test=splits["test"], test_labels=labels["test"],
    )


def _load_fake(dcfg: dict) -> BaseSplits:
    nc, size = dcfg["num_classes"], dcfg["image_size"]
    pool = FakeImageDataset(dcfg["n_train"], nc, size, offset=0)
    val = FakeImageDataset(dcfg["n_val"], nc, size, offset=100_000)
    test = FakeImageDataset(dcfg["n_test"], nc, size, offset=200_000)
    return BaseSplits(pool, pool.labels, val, val.labels, test, test.labels)


def load_base_splits(dataset: str, cfg: dict, root: Path | None = None) -> BaseSplits:
    """Carrega (e guarda em cache na memória) os conjuntos oficiais de um dataset."""
    dcfg = dataset_cfg(cfg, dataset)
    root = Path(root) if root else default_data_root()
    key = (dataset, str(root), json.dumps(dcfg, sort_keys=True))
    if key not in _BASE_CACHE:
        if dataset == "flowers102":
            _BASE_CACHE[key] = _load_flowers102(root)
        elif dataset == "bloodmnist":
            _BASE_CACHE[key] = _load_bloodmnist(root, dcfg.get("image_size", 224))
        elif dataset == "fake":
            _BASE_CACHE[key] = _load_fake(dcfg)
        else:
            raise ValueError(f"Não há carregador para o dataset '{dataset}'.")
    return _BASE_CACHE[key]


@dataclass
class DataSplits:
    """Treino, validação e teste de um (dataset, cenário, seed), já com transformações."""
    train: TransformSubset
    val: TransformSubset
    test: TransformSubset
    num_classes: int
    train_labels: np.ndarray
    val_labels: np.ndarray
    test_labels: np.ndarray


def build_splits(
    dataset: str, scenario: str, seed: int, cfg: dict,
    root: Path | None = None, train_augment: bool = True,
) -> DataSplits:
    dcfg = dataset_cfg(cfg, dataset)
    scfg = scenario_cfg(cfg, dataset, scenario)
    base = load_base_splits(dataset, cfg, root)
    train_idx, val_idx = scenario_indices(dcfg, scfg, base.pool_labels, seed)

    eval_tf = build_transform(cfg, train=False)
    train = TransformSubset(base.pool, train_idx, build_transform(cfg, train=train_augment))
    if val_idx is not None:
        val = TransformSubset(base.pool, val_idx, eval_tf)
        val_labels = base.pool_labels[val_idx]
    else:
        val = TransformSubset(base.val, np.arange(len(base.val_labels)), eval_tf)
        val_labels = base.val_labels
    test = TransformSubset(base.test, np.arange(len(base.test_labels)), eval_tf)
    return DataSplits(
        train=train, val=val, test=test, num_classes=dcfg["num_classes"],
        train_labels=base.pool_labels[train_idx], val_labels=val_labels,
        test_labels=base.test_labels,
    )


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------

def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, seed: int,
    num_workers: int = 0, pin_memory: bool = False,
) -> DataLoader:
    
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=seed_worker, generator=make_generator(seed),
        # No Windows, recriar workers a cada época é caro (spawn); no Linux/Colab nada muda.
        persistent_workers=num_workers > 0 and sys.platform == "win32",
    )



def build_loaders(
    splits: DataSplits, batch_size: int, seed: int, num_workers: int = 0, pin_memory: bool = False
) -> dict[str, DataLoader]:
    return {
        "train": make_loader(splits.train, batch_size, True, seed, num_workers, pin_memory),
        "val": make_loader(splits.val, batch_size, False, seed, num_workers, pin_memory),
        "test": make_loader(splits.test, batch_size, False, seed, num_workers, pin_memory),
    }
