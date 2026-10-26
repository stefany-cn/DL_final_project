"""ResNet-18 com congelamento por lista de módulos e BatchNorm congelada em modo eval()."""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from tlsel.techniques import MODULE_NAMES, Technique


class TransferResNet(nn.Module):
    """Envolve uma ResNet-18 e controla quais módulos de topo são treináveis.

    Os módulos congelados ficam com ``requires_grad=False`` e em modo ``eval()``. Como
    ``train()`` foi sobrescrito, chamar ``model.train()`` não tira esses módulos do modo
    eval, e as estatísticas das BatchNorm congeladas não mudam durante o treino.
    """

    def __init__(self, net: nn.Module, trainable_modules: tuple[str, ...] | list[str]):
        super().__init__()
        self.net = net
        self.trainable_modules: list[str] = []
        self.set_trainable_modules(trainable_modules)

    @property
    def frozen_modules(self) -> list[str]:
        return [name for name in MODULE_NAMES if name not in self.trainable_modules]

    def set_trainable_modules(self, names) -> None:
        unknown = set(names) - set(MODULE_NAMES)
        if unknown:
            raise ValueError(f"Módulos desconhecidos: {sorted(unknown)}")
        self.trainable_modules = [name for name in MODULE_NAMES if name in names]
        for name in MODULE_NAMES:
            for p in self.stage(name).parameters():
                p.requires_grad_(name in self.trainable_modules)
        self.train(self.training)

    def stage(self, name: str) -> nn.Module:
        return getattr(self.net, name)

    def train(self, mode: bool = True) -> "TransferResNet":
        super().train(mode)
        for name in self.frozen_modules:
            self.stage(name).eval()
        return self

    def forward(self, x):
        return self.net(x)


def build_model(
    technique: Technique, num_classes: int, use_pretrained: bool = True,
    weights_name: str = "IMAGENET1K_V1",
) -> TransferResNet:
    """Cria a ResNet-18 da técnica, com a cabeça ``fc`` substituída por uma nova camada linear.

    A inicialização da nova cabeça (e da rede inteira no treino do zero) usa o gerador
    global do torch, então chame ``set_seed`` antes. ``use_pretrained=False`` força pesos
    aleatórios (usado no dataset fake para não baixar nada).
    """
    pretrained = technique.pretrained and use_pretrained
    net = resnet18(weights=ResNet18_Weights[weights_name] if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return TransferResNet(net, technique.initial_modules)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Devolve (parâmetros treináveis, parâmetros totais)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
