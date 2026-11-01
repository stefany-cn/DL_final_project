# Checklist de reprodutibilidade

Responsável pela checagem final: Pessoa A. Marque cada item antes da entrega do artigo.

## Ambiente

- [ ] Versões das bibliotecas registradas: cada JSON de resultado guarda `torch_version` e
      `torchvision_version`; registrar também as versões de `medmnist`, `numpy`, `scikit-learn`
      e `scipy` usadas no Colab (`pip freeze > experiments/pip_freeze_<pessoa>.txt`).
      Progresso: Pessoa A em `experiments/pip_freeze_A.txt`; faltam B, C e D.
- [ ] Hardware usado registrado (modelo da GPU de cada pessoa, por exemplo T4 no Colab), além do
      campo `device` de cada JSON.

  | Pessoa | Onde rodou | GPU | Sistema e Python | PyTorch |
  |---|---|---|---|---|
  | A | Computador local | NVIDIA GeForce RTX 5070 Ti (16 GB) | Windows 11, Python 3.13.2 | 2.14.1+cu130, torchvision 0.29.1+cu130 |
  | B | | | | |
  | C | | | | |
  | D | | | | |

## Protocolo

- [x] Seeds listadas: 0 a 4 em `flowers102/k5`, `flowers102/k10` e `bloodmnist/frac10`; 0 a 2 em
      `bloodmnist/frac100`; seed 0 na busca de LR (ver `configs/default.yaml`).
- [ ] Configs versionadas: `configs/default.yaml`, `configs/owners.yaml` e todos os
      `configs/lr/<tecnica>.yaml` estão no git.
      Progresso: `default.yaml`, `owners.yaml`, `lr/scratch.yaml`, `lr/lp.yaml` e
      `lr/stages_34.yaml` no git; faltam os LRs das técnicas de B, C e D.
- [ ] Commit/tag do protocolo criado (`v1-protocolo`) e todos os JSON com o mesmo `git_commit`
      ou com commits posteriores sem mudanças no código comum (conferir com `DECISOES.md`).
      Pendente: a tag `v1-protocolo` ainda não foi criada. Como o `--autosave` faz um commit por
      execução, os JSON nunca terão todos o mesmo `git_commit`; vale o critério "commits
      posteriores sem mudanças no código comum". A única mudança em `src/` depois do início
      dos treinos é o `persistent_workers` no Windows (`DECISOES.md`, 2026-10-31).
- [x] Todas as decisões do `DECISOES.md` estão confirmadas ou atualizadas.

## Resultados

- [ ] Resultados brutos em `results/` (JSON e `_preds.npz` de cada execução), versionados no git.
- [ ] `python -m tlsel.cli.status` mostra as 282 execuções concluídas.
      Progresso em 2026-11-01: 72/282 (Pessoa A: 72/72).
- [ ] Comando para reproduzir cada tabela e figura documentado:
  - Tabelas de desempenho e Wilcoxon: `python -m analysis.stats --results-root results`
  - Tabelas da P2: `python -m analysis.p2_metrics --results-root results`
  - Figuras 1 a 5: `python -m analysis.plots --results-root results --out figures`
  - Matrizes de confusão e F1 por classe: `python -m analysis.errors --results-root results --out figures`
  - Tudo de uma vez: `make analysis`

## O que não é determinístico

- [ ] Documentado no artigo que o determinismo total em GPU não é garantido: mesmo com seeds
      fixas e cuDNN determinístico, algumas operações de convolução em GPU e a precisão mista
      (`torch.autocast` + `GradScaler`) podem gerar pequenas diferenças entre execuções.
- [ ] Documentado que diferentes GPUs e versões do PyTorch/cuDNN podem mudar os números finais.
- [ ] Documentado que o tempo de treino (`train_time_s`) depende do hardware e da carga do Colab.
