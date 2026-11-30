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
  | C | Google Colab | Tesla T4 (GPU indicada no Passo P.5 do guia) | Linux (Colab) | 2.11.0+cu130, torchvision 0.26.0+cu130 |
  | D | Google Colab | Tesla T4 (GPU indicada no Passo P.5 do guia) | Linux (Colab) | 2.14.1+cu130, torchvision 0.29.1+cu130 |

  Nas pessoas C e D, o PyTorch é o que vinha instalado no Colab no dia da execução (o
  `requirements-colab.txt` não fixa a versão); por isso as duas linhas diferem. O ambiente
  Colab é confirmado pelo fuso UTC (`+00:00`) do campo `timestamp` de todos os JSON delas.

## Protocolo

- [x] Seeds listadas: 0 a 4 em `flowers102/k5`, `flowers102/k10` e `bloodmnist/frac10`; 0 a 2 em
      `bloodmnist/frac100`; seed 0 na busca de LR (ver `configs/default.yaml`).
- [x] Configs versionadas: `configs/default.yaml`, `configs/owners.yaml` e todos os
      `configs/lr/<tecnica>.yaml` estão no git (os 10 arquivos de LR, conferido em 2026-11-29).
- [ ] Commit/tag do protocolo criado (`v1-protocolo`) e todos os JSON com o mesmo `git_commit`
      ou com commits posteriores sem mudanças no código comum (conferir com `DECISOES.md`).
      A tag `v1-protocolo` não foi criada. Como o `--autosave` faz um commit por execução, os
      JSON nunca terão todos o mesmo `git_commit`; vale o critério "commits posteriores sem
      mudanças no código comum", que foi cumprido: não há commits em `src/` depois de
      2026-11-01, e a única mudança depois do início dos treinos é o `persistent_workers` no
      Windows (`DECISOES.md`, 2026-10-31).
- [x] Todas as decisões do `DECISOES.md` estão confirmadas ou atualizadas.

## Resultados

- [x] Resultados brutos em `results/` (JSON e `_preds.npz` de cada execução), versionados no git:
      180 treinos (JSON e NPZ), 66 da busca de LR e 36 da seleção.
- [x] As 282 execuções do plano estão concluídas (`results/completeness.csv`: 282 `done`,
      conferido em 2026-11-29).
- [x] Comando para reproduzir cada tabela e figura documentado (README, seção "Como reproduzir"):
  - Tabelas de desempenho e Wilcoxon: `python -m analysis.stats --results-root results`
  - Tabelas da P2: `python -m analysis.p2_metrics --results-root results`
  - Figuras 1 a 5: `python -m analysis.plots --results-root results --out figures`
  - Matrizes de confusão e F1 por classe: `python -m analysis.errors --results-root results --out figures`
  - Tudo de uma vez: `make analysis`
  - Tabelas da reta final (Tabela 1, H1, âncora MedMNIST, custo, diagnósticos da P2 e
    `numeros_P1.md`/`numeros_P2.md`): só pelos notebooks `02_analise_P1.ipynb` e
    `03_analise_P2_erros.ipynb` (lista no README, seção "Análises")

## O que não é determinístico

- [ ] Documentado no artigo que o determinismo total em GPU não é garantido: mesmo com seeds
      fixas e cuDNN determinístico, algumas operações de convolução em GPU e a precisão mista
      (`torch.autocast` + `GradScaler`) podem gerar pequenas diferenças entre execuções.
- [ ] Documentado que diferentes GPUs e versões do PyTorch/cuDNN podem mudar os números finais.
- [ ] Documentado que o tempo de treino (`train_time_s`) depende do hardware e da carga do Colab.
