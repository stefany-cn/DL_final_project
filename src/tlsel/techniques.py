"""Mapeamento entre o ID de cada técnica, os pesos iniciais e os módulos treináveis.

Para adicionar uma nova combinação de estágios basta usar um ID no formato
``stages_<dígitos>`` (por exemplo, ``stages_123``): os módulos são derivados do nome.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

STEM = ("conv1", "bn1")
STAGES = ("layer1", "layer2", "layer3", "layer4")
HEAD = "fc"
MODULE_NAMES = STEM + STAGES + (HEAD,)

STAGE_TECHNIQUES = tuple(f"stages_{a}{b}" for a, b in combinations(range(1, 5), 2))
TECHNIQUES = ("scratch", "lp", "ft", "lpft") + STAGE_TECHNIQUES


@dataclass(frozen=True)
class Technique:
    name: str
    pretrained: bool
    # Módulos treináveis (no lpft, os da fase 2).
    trainable_modules: tuple[str, ...]
    # Só no lpft: módulos treináveis da fase 1.
    phase1_modules: tuple[str, ...] | None = None

    @property
    def two_phase(self) -> bool:
        return self.phase1_modules is not None

    @property
    def initial_modules(self) -> tuple[str, ...]:
        return self.phase1_modules if self.two_phase else self.trainable_modules


def stages_to_technique(stages: list[str] | tuple[str, ...]) -> str:
    """Converte uma lista de estágios em ID, por exemplo ["layer4", "layer2"] -> "stages_24"."""
    digits = sorted(STAGES.index(s) + 1 for s in stages)
    return "stages_" + "".join(str(d) for d in digits)


def technique_to_stages(name: str) -> list[str]:
    """Converte um ID ``stages_*`` na lista de estágios, por exemplo "stages_24" -> ["layer2", "layer4"]."""
    digits = name.removeprefix("stages_")
    if not name.startswith("stages_") or not digits or any(d not in "1234" for d in digits):
        raise ValueError(f"ID de combinação de estágios inválido: '{name}'.")
    if len(set(digits)) != len(digits):
        raise ValueError(f"Estágio repetido em '{name}'.")
    return [STAGES[int(d) - 1] for d in sorted(digits)]


def get_technique(name: str) -> Technique:
    if name == "scratch":
        return Technique(name, pretrained=False, trainable_modules=MODULE_NAMES)
    if name == "lp":
        return Technique(name, pretrained=True, trainable_modules=(HEAD,))
    if name == "ft":
        return Technique(name, pretrained=True, trainable_modules=MODULE_NAMES)
    if name == "lpft":
        return Technique(name, pretrained=True, trainable_modules=MODULE_NAMES,
                         phase1_modules=(HEAD,))
    if name.startswith("stages_"):
        return Technique(name, pretrained=True,
                         trainable_modules=tuple(technique_to_stages(name)) + (HEAD,))
    raise ValueError(f"Técnica desconhecida: '{name}'. Opções: {', '.join(TECHNIQUES)}.")
