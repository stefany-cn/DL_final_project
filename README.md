# Quais camadas ajustar? Transfer learning e seleção automática de blocos com poucos dados

Repositório do trabalho final da disciplina de Aprendizado Profundo (UFRGS).

**Artigo:** [link para o artigo](ADICIONAR_LINK_DO_ARTIGO)

## Visão geral

O projeto compara, de forma controlada, quatro configurações de treino de uma ResNet-18
(treino do zero, linear probing, fine-tuning completo e LP-FT) em dois datasets: o
**Flowers102**, de domínio próximo ao ImageNet, e o **BloodMNIST**, de domínio distante, com
diferentes quantidades de dados de treino. Além disso, propõe uma **seleção automática** de
quais 2 dos 4 estágios residuais da ResNet-18 devem ser ajustados, escolhidos antes do treino
pela norma relativa do gradiente medida em poucos batches.

**Perguntas de pesquisa**

- **P1:** como o desempenho das técnicas de transfer learning varia com a distância entre o
  domínio de destino e o ImageNet e com a quantidade de dados de treino?
- **P2:** escolher automaticamente quais blocos ajustar, com base no gradiente medido em poucos
  batches, alcança o desempenho da melhor escolha possível com menos parâmetros treináveis?

**Hipóteses**

- **H1:** no Flowers102, o linear probing fica próximo do fine-tuning completo; no BloodMNIST,
  o fine-tuning completo supera claramente o linear probing.
- **H2:** o LP-FT iguala ou supera o fine-tuning completo, com menor desvio padrão entre seeds,
  principalmente com poucos dados.
- **H3:** a seleção automática supera as escolhas manuais (estágios 3 e 4; estágios 1 e 2) e a
  escolha aleatória, aproximando-se da melhor combinação encontrada por busca exaustiva.

### Técnicas

| ID | Técnica | Pesos iniciais | O que é treinado |
|---|---|---|---|
| `scratch` | Treino do zero | Aleatórios | Toda a rede |
| `lp` | Linear probing | ImageNet | Apenas `fc` |
| `ft` | Fine-tuning completo | ImageNet | Toda a rede |
| `lpft` | LP-FT | ImageNet | Fase 1: apenas `fc`; fase 2: toda a rede |
| `stages_XY` | Estágios X e Y (6 combinações) | ImageNet | `layerX`, `layerY` e `fc` |

### Cenários

| Dataset | Cenário | Treino | Seeds |
|---|---|---|---|
| Flowers102 | `k5` | 5 imagens por classe (510) | 0 a 4 |
| Flowers102 | `k10` | 10 imagens por classe (1.020) | 0 a 4 |
| BloodMNIST | `frac10` | 10% do treino oficial, estratificado | 0 a 4 |
| BloodMNIST | `frac100` | treino oficial completo (11.959) | 0 a 2 |

No Flowers102, para cada seed, o treino e a validação oficiais (20 imagens por classe) são
juntados e repartidos por classe em 10 para treino e 10 para validação; o `k5` usa as 5
primeiras das 10. O teste oficial é sempre o mesmo. No BloodMNIST, a validação e o teste
oficiais são sempre os mesmos.

## Requisitos

- Python 3.10 ou superior.
- GPU recomendada (os testes e o smoke test rodam em CPU).

## Instalação local

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Ou simplesmente `make install`.

## Variáveis de ambiente

| Variável | Padrão | Uso |
|---|---|---|
| `DATA_ROOT` | `./data` | Onde os datasets são baixados. No Colab, aponte para uma pasta do Google Drive. |
| `RESULTS_ROOT` | `./results` | Onde os resultados são gravados. |
| `CHECKPOINT_ROOT` | `./checkpoints` | Onde os pesos são salvos com `--save-checkpoint` (fora do git). |

## Testes e smoke test

```bash
make test        # ou: pytest
make smoke       # CPU, dataset fake, sem download; grava em results_smoke/
make smoke-real  # opcional: mesmo roteiro nos datasets reais (faz download)
make clean-smoke # apaga results_smoke/
```

O `make smoke` roda uma execução de cada técnica, uma busca de LR curta do `lp` e do `lpft`
(as duas etapas) e as duas variantes da seleção no dataset sintético `fake`, e confere o
formato de todos os arquivos gravados (21 JSON). Leva menos de um minuto em CPU.

## Comandos

Todos os comandos rodam a partir da raiz do repositório e têm `--help`.

```bash
# Uma execução
python -m tlsel.cli.run --dataset bloodmnist --scenario frac10 --technique ft --seed 0
python -m tlsel.cli.run --dataset flowers102 --scenario k5 --technique lp --seed 3 --lr 0.01

# Todas as execuções de uma pessoa (pula as já concluídas)
python -m tlsel.cli.run_batch --owner B
python -m tlsel.cli.run_batch --owner B --dataset flowers102      # filtros opcionais
python -m tlsel.cli.run_batch --owner C --include-selection       # inclui as medições da seleção
python -m tlsel.cli.run_batch --owner C --only-selection          # só as medições da seleção

# Busca de learning rate (grava configs/lr/<tecnica>.yaml)
python -m tlsel.cli.lr_search --technique ft --dataset bloodmnist
python -m tlsel.cli.lr_search --owner A

# Seleção automática
python -m tlsel.cli.select --dataset bloodmnist --scenario frac10 --seed 0 --variant warmup

# Planejamento e progresso
python -m tlsel.cli.plan     # gera experiments/plan.csv (282 execuções)
python -m tlsel.cli.status   # concluídas e pendentes por pessoa
```

Opções comuns aos comandos de execução: `--smoke` (no máximo 1 época com poucos batches,
resultados em `results_smoke/`), `--force` (refaz execuções concluídas), `--device cuda|cpu`
e `--autosave` (ao fim de cada execução, faz commit e push só dos arquivos dela; se o envio
falhar, avisa, copia os arquivos para a pasta `BACKUP_ROOT` e tenta de novo depois).

Total de execuções: 180 treinos principais (10 técnicas x 18 pares cenário/seed), 66 da busca
de LR (10 técnicas x 2 datasets x 3 valores, mais 2 x 3 da etapa do `lp_lr` do `lpft`) e 36
medições da seleção (18 pares x 2 variantes).

**Busca de LR do `lpft`:** em cada dataset, a etapa 1 escolhe o `lp_lr` (LR da fase 1) com a
grade do `lp`, e a etapa 2, com esse `lp_lr`, escolhe o LR da fase 2. Os dois valores ficam
em `configs/lr/lpft.yaml`.

## Divisão de responsabilidades

| Pessoa | Técnicas que treina | Outras responsabilidades |
|---|---|---|
| A | `scratch`, `lp`, `stages_34` | Notebook de verificação dos dados; checklist de reprodutibilidade |
| B | `ft`, `lpft` | Baseline inicial no BloodMNIST `frac100` comparado ao MedMNIST |
| C | `stages_12`, `stages_23` e seleção automática (`warmup` e `random_head`) | Análise de erros; interpretação da P2/H3 |
| D | `stages_13`, `stages_14`, `stages_24` | Agregação, estatística e gráficos; plano de experimentos |

O mapeamento fica em [`configs/owners.yaml`](configs/owners.yaml); os scripts de lote leem
esse arquivo.

## Fluxo de trabalho de cada pessoa

1. **Fase 0 (grupo):** revisar os valores marcados com "Fase 0" em
   [`configs/default.yaml`](configs/default.yaml) e as decisões em [`DECISOES.md`](DECISOES.md),
   rodar `make test` e `make smoke`, e criar a tag do protocolo (veja abaixo).
2. **Busca de LR:** `python -m tlsel.cli.lr_search --owner <letra>`. Cada técnica grava
   o próprio `configs/lr/<tecnica>.yaml`, então ninguém edita o arquivo de outra pessoa.
   Sem esse arquivo, os treinos principais falham com uma mensagem pedindo a busca (ou `--lr`).
3. **Treinos:** `python -m tlsel.cli.run_batch --owner <letra>` (a Pessoa C acrescenta
   `--include-selection`). Execuções concluídas são puladas.
4. **Envio dos resultados:** com `--autosave` (ligado no notebook do Colab), cada resultado
   é enviado ao GitHub assim que a execução termina. Sem ele, faça `git add`, commit e push
   ao fim de cada sessão.
5. **Status:** `python -m tlsel.cli.status` mostra o que falta para cada pessoa.

Guia passo a passo para o grupo: [`GUIA_PASSO_A_PASSO.md`](GUIA_PASSO_A_PASSO.md) (completo) e
[`guias/`](guias/) (um guia por pessoa).

### Uso no Google Colab

Use [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb): troque a letra em
`OWNER` e rode as células em ordem. O notebook monta o Drive e aponta `DATA_ROOT` para
`/content/drive/MyDrive/dl-projeto/data`, para os datasets não serem baixados a cada sessão.
O token do GitHub fica nos Secrets do Colab, nunca no notebook. O `REPO_URL` só é escrito na
célula 1 desse notebook; os notebooks `00_data_check` e `01_analysis` o leem do Drive.

- As células 8 (busca de LR) e 9 (treinos) usam `--autosave`: cada resultado é enviado sozinho
  ao GitHub. Se o envio falhar, uma cópia vai para `dl-projeto/backup` no Drive e é enviada
  na próxima execução.
- **Rode a célula 10 (salvar o progresso) antes de encerrar a sessão**, como garantia. Ela
  envia `results/`, `results/tables/`, `configs/lr/`, `figures/` e `experiments/`.
- O Colab gratuito desconecta: rode o lote em partes (por exemplo, `--dataset flowers102`
  primeiro e depois `--dataset bloodmnist`). Ao reconectar, rode as células de novo: o que já
  foi concluído é pulado.

## Formato dos resultados

Cada execução grava os próprios arquivos (nunca um CSV compartilhado):

- Treinos principais: `results/runs/<dataset>/<cenario>/<tecnica>/seed<k>.json` e
  `seed<k>_preds.npz` (com `y_true`, `y_pred` e `probs` do teste).
- Busca de LR: `results/lr_search/<dataset>/<tecnica>/lr<valor>.json` (no `lpft`, também
  `lp_lr<valor>.json` para a etapa 1).
- Seleção: `results/selection/<dataset>/<cenario>/<variante>/seed<k>.json`.

O JSON é gravado só no fim da execução (arquivo temporário e renomeação), então uma
execução interrompida nunca parece concluída. Os campos estão em
[`src/tlsel/results.py`](src/tlsel/results.py). Os arquivos JSON e NPZ são versionados no git;
os pesos dos modelos não.

## Análises

```bash
make analysis-fake   # gera results_fake/ e roda todas as análises sobre ele
make analysis        # roda as análises sobre results/ e grava as figuras em figures/
```

| Script | Saída |
|---|---|
| `analysis.aggregate` | `summary.csv` (uma linha por treino) e `completeness.csv` |
| `analysis.stats` | média, desvio, IC 95%, Wilcoxon com Holm, desvio entre seeds (H2), em CSV e LaTeX |
| `analysis.p2_metrics` | taxa de acerto, posição e regret da seleção; frequência dos estágios escolhidos |
| `analysis.plots` | 5 figuras do artigo (PDF e PNG) |
| `analysis.errors` | matrizes de confusão, F1 por classe e pares mais confundidos |

As tabelas ficam em `<results-root>/tables/`. Resultados fictícios ficam só em
`results_fake/`, que está no `.gitignore`.

## Registro de decisões

Toda decisão metodológica (ou mudança de valor do config) vai para
[`DECISOES.md`](DECISOES.md), com data, decisão, motivo e responsável. Ao confirmar uma
decisão na Fase 0, troque "A confirmar na Fase 0" por "Confirmada" e atualize a data.

**Regra do código comum:** depois do início dos treinos, mudanças em `data.py`, `models.py`,
`techniques.py` ou `train.py` só com aviso ao grupo e registro no `DECISOES.md`, porque podem
invalidar resultados já obtidos. Quando o protocolo for congelado, criem uma tag:

```bash
git tag v1-protocolo
git push origin v1-protocolo
```

Cada JSON registra o commit usado (`git_commit`) e um hash da configuração (`config_hash`).

## Reprodutibilidade

As seeds controlam a amostragem dos dados, a inicialização e a ordem dos batches (`random`,
`numpy` e `torch` fixados, cuDNN determinístico, `torch.Generator` e `worker_init_fn` nos
DataLoaders). Mesmo assim, **o determinismo total em GPU não é garantido**: algumas operações
de convolução e a precisão mista podem gerar pequenas diferenças entre execuções. Veja o
checklist em [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Estrutura

```
configs/        default.yaml (hiperparâmetros), owners.yaml (responsáveis), lr/ (LR por técnica)
src/tlsel/      código comum: dados, modelo, técnicas, treino, seleção, resultados, CLI
analysis/       agregação, estatística, métricas da P2, gráficos e erros
experiments/    plan.csv gerado por tlsel.cli.plan
results/        resultados reais (versionados)
figures/        figuras do artigo (versionadas)
notebooks/      colab_runner, verificação dos dados e análises
tests/          testes automatizados (CPU, sem download)
```

---

## Adendo (24/11): divisão de trabalho da reta final

As seções "Divisão de responsabilidades" e "Fluxo de trabalho de cada pessoa", acima,
descrevem a **fase de treino**, com quatro pessoas (A, B, C e D). Elas continuam valendo como
registro de quem rodou cada técnica, e o `configs/owners.yaml` ainda usa essa divisão.

Os treinos terminaram em 12/11: as 282 execuções (180 treinos principais, 66 da busca de LR e
36 medições da seleção) estão em `results/`. Da análise até a entrega do artigo, em
**30/11**, o trabalho está dividido entre **três pessoas**:

| Pessoa | Papel | Ferramenta | Entrega |
|---|---|---|---|
| Pessoa 1 | Análise da P1 (H1 e H2) | [`notebooks/02_analise_P1.ipynb`](notebooks/02_analise_P1.ipynb) | Tabela 1, Figuras 1 a 3, comparação com o MedMNIST, `results/tables/numeros_P1.md` e o rascunho dos resultados da P1 |
| Pessoa 2 | Análise da P2 (H3) e análise de erros | [`notebooks/03_analise_P2_erros.ipynb`](notebooks/03_analise_P2_erros.ipynb) | Tabela 2, Figuras 4 e 5, matrizes de confusão, `results/tables/numeros_P2.md` e o rascunho dos resultados da P2, dos erros e da discussão da H3 |
| Pessoa 3 | Artigo | Documento do artigo (fora do repositório) | Introdução, trabalhos relacionados, dados, método, discussão, conclusão e a versão final |

**Os notebooks 02 e 03:**

- não precisam de GPU, do Google Drive nem do download dos datasets: leem só `results/`;
- clonam o repositório sozinhos no Colab, com o token dos Secrets (`GITHUB_TOKEN`);
- rodam as análises numa pasta temporária e enviam ao GitHub **só os arquivos do próprio
  dono**, então as duas pessoas podem rodar ao mesmo tempo sem conflito;
- substituem o [`notebooks/01_analysis.ipynb`](notebooks/01_analysis.ipynb), que agora só
  serve para testar as análises com dados fictícios e indica para onde foi cada parte dele.

**Saídas:**

| Pasta | Conteúdo |
|---|---|
| `results/tables/` | Tabelas em CSV e LaTeX (`booktabs`) e os resumos `numeros_P1.md` e `numeros_P2.md` |
| `figures/` | Figuras do artigo em PDF (para o artigo) e PNG (para visualizar) |
| `results/summary.csv` e `results/completeness.csv` | Uma linha por treino e o status de cada execução do plano |

**Calendário:** notebooks rodados até 24/11; rascunhos dos resultados até 25/11; versão
completa do artigo até 27/11; revisão cruzada em 28/11; entrega em 30/11.

O passo a passo de cada pessoa está em
[`guias/PLANO_FINAL_3_PESSOAS.md`](guias/PLANO_FINAL_3_PESSOAS.md).
