# Quais camadas ajustar? Transfer learning e seleção automática de blocos com poucos dados

Repositório do trabalho final da disciplina de Aprendizado Profundo (UFRGS). Ele contém o
código, as configurações, todos os resultados brutos e as tabelas e figuras do artigo.

**Artigo:** [projeto no Overleaf](https://www.overleaf.com/project/6ac14a880c75917b379aca43/share#ac7e4d5b235599d713091eda5ec474009eb505149730454d)

**Para reproduzir:** veja a seção [Como reproduzir](#como-reproduzir). As tabelas e figuras
do artigo saem dos resultados já versionados em poucos minutos, sem GPU e sem baixar os
datasets.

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

| Dataset | Cenário | Treino | Épocas máximas | Seeds |
|---|---|---|---|---|
| Flowers102 | `k5` | 5 imagens por classe (510) | 50 | 0 a 4 |
| Flowers102 | `k10` | 10 imagens por classe (1.020) | 50 | 0 a 4 |
| BloodMNIST | `frac10` | 10% do treino oficial, estratificado (1.195) | 30 | 0 a 4 |
| BloodMNIST | `frac100` | treino oficial completo (11.959) | 15 | 0 a 2 |

No Flowers102, para cada seed, o treino e a validação oficiais (20 imagens por classe) são
juntados e repartidos por classe em 10 para treino e 10 para validação; o `k5` usa as 5
primeiras das 10. O teste oficial é sempre o mesmo. No BloodMNIST, a validação e o teste
oficiais são sempre os mesmos. A mesma seed gera o mesmo subconjunto para todas as técnicas,
então as comparações são pareadas.

### Protocolo de treino

Todos os valores estão em [`configs/default.yaml`](configs/default.yaml); as decisões e os
motivos, em [`DECISOES.md`](DECISOES.md).

- **Modelo:** ResNet-18 do torchvision, pesos `IMAGENET1K_V1`, `fc` trocada por uma nova
  `Linear(512, n_classes)`. As BatchNorm das partes congeladas ficam em modo `eval()`.
- **Entrada:** 224 x 224 (o BloodMNIST é baixado do MedMNIST já em 224 x 224), normalização do
  ImageNet em todas as técnicas. Treino: `RandomResizedCrop(224, scale=(0.8, 1.0))` e
  espelhamento horizontal; validação e teste: `Resize(256)` e `CenterCrop(224)`.
- **Otimização:** SGD (momentum 0,9, weight decay 1e-4), cosine annealing, batch 64, precisão
  mista em GPU, early stopping com paciência de 8 épocas pelo F1 macro na validação (os
  melhores pesos são restaurados antes do teste).
- **LP-FT:** fase 1 com 10 épocas só na cabeça; a fase 2 tem o mesmo número máximo de épocas
  das outras técnicas.
- **Busca de learning rate:** 3 valores por técnica e dataset, seed 0, no cenário com menos
  dados (`k5` e `frac10`), escolhendo o maior F1 macro na validação. Os valores escolhidos
  estão em [`configs/lr/`](configs/lr/): 0,01 para quase todas as técnicas; `lp` no
  Flowers102 com 0,1; `lpft` com `lp_lr` 0,1 e LR da fase 2 de 0,01 (Flowers102) e 0,001
  (BloodMNIST).
- **Seleção automática:** norma relativa do gradiente (‖∇W‖ / ‖W‖) de cada estágio, média
  de 10 batches, escolhendo os 2 maiores. Variante principal `warmup`: mede depois de
  aquecer a cabeça por 3 épocas (LR 0,01). Ablação `random_head`: mede com a cabeça
  recém-inicializada.
- **Métrica e estatística:** F1 macro no teste; média, desvio padrão e IC 95% entre seeds;
  Wilcoxon pareado agrupando os pares (cenário, seed) de cada dataset, com correção de Holm.

## Resultados principais

Todas as 282 execuções do plano estão concluídas (`results/completeness.csv`). Os números
abaixo vêm de [`results/tables/numeros_P1.md`](results/tables/numeros_P1.md) e
[`results/tables/numeros_P2.md`](results/tables/numeros_P2.md) (F1 macro médio no teste).

- **H1 (confirmada em parte):** o linear probing fica abaixo do fine-tuning completo nos
  dois datasets, por uma margem parecida (de 5,4 a 7,9 pontos; o LP alcança de 92% a 95% do
  FT). No BloodMNIST isso era esperado; no Flowers102, o LP não ficou próximo do FT como
  previsto. Wilcoxon LP x FT: p (Holm) = 0,035 no Flowers102 e 0,094 no BloodMNIST.
- **H2 (não confirmada):** o LP-FT ficou abaixo do FT nos 4 cenários (de 0,2 a 1,8 pontos) e
  teve desvio entre seeds menor que o do FT em só 1 dos 4.
- **H3 (não confirmada):** a seleção automática escolheu `stages_12` nas 36 medições, nas
  duas variantes (`warmup` e `random_head`), e nunca acertou a melhor combinação. Essa
  escolha treina só 0,73 milhão de parâmetros (6,5% do FT), mas no Flowers102 ficou em
  último lugar entre as 6 combinações (regret de 0,07 a 0,08) e abaixo de `stages_34`
  (p (Holm) = 0,035). No BloodMNIST o regret foi de no máximo 0,003. Na análise pós-hoc,
  inverter o critério (escolher os estágios com menor escore) se sai melhor no Flowers102;
  isso fica só como trabalho futuro.
- **Melhor técnica por cenário:** `stages_24` no Flowers102 (`k5` e `k10`), `ft` no
  BloodMNIST `frac10` e `stages_23` no BloodMNIST `frac100` (empatada com o `ft` em 0,992).

## Como reproduzir

Há dois níveis. O primeiro basta para conferir todos os números do artigo.

### Nível 1: tabelas e figuras a partir dos resultados versionados (CPU, poucos minutos)

Os resultados brutos de todas as execuções estão no git (`results/`), então não é preciso GPU
nem baixar os datasets.

```bash
git clone https://github.com/stefany-cn/DL_final_project.git
cd DL_final_project
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
make install                     # ou: pip install -r requirements.txt && pip install -e .
make analysis                    # tabelas em results/tables/ e figuras em figures/
```

O `make analysis` gera `summary.csv`, `completeness.csv`, as tabelas de estatística, de
Wilcoxon e da P2, as Figuras 1 a 5 e as matrizes de confusão (lista na seção
[Análises](#análises)). As demais tabelas do artigo saem dos notebooks
[`02_analise_P1.ipynb`](notebooks/02_analise_P1.ipynb) e
[`03_analise_P2_erros.ipynb`](notebooks/03_analise_P2_erros.ipynb). Para rodá-los só para
conferir:

1. Abra o notebook a partir da pasta `notebooks/` (localmente) ou no Colab.
2. Na célula 1, deixe `ENVIAR = False`.
3. Rode todas as células, menos a última (a de envio ao GitHub).

Atenção: a célula de preparação roda `git config user.name` e `user.email` no repositório com
os valores da célula 1; troque-os pelos seus antes de rodar localmente. No Colab, o notebook
clona o repositório sozinho e, sem token, só não consegue enviar.

Para confirmar, compare os arquivos gerados com os versionados (`git status` e `git diff`).
As análises não têm aleatoriedade, então as tabelas devem sair iguais. Os PDFs gerados pelo
`make analysis` podem diferir só na data gravada nos metadados; para evitar isso, rode com
`SOURCE_DATE_EPOCH=0`, como fazem os notebooks.

### Nível 2: refazer os experimentos (GPU)

1. **Instalação e testes:** `make install`, depois `make test` e `make smoke` (CPU, dataset
   sintético, sem download; menos de um minuto).
2. **Dados:** baixados automaticamente na primeira execução em `DATA_ROOT` (padrão `./data`):
   o Flowers102 pelo torchvision e o BloodMNIST pelo pacote `medmnist`. Os pesos do ImageNet
   vêm do torchvision.
3. **Busca de LR (opcional):** os LRs usados já estão em `configs/lr/`. Para refazer a busca:
   `python -m tlsel.cli.lr_search --owner <A|B|C|D>` para cada letra.
4. **Treinos e seleção:** `python -m tlsel.cli.run_batch --owner <A|B|C|D>` para cada letra
   (na C, acrescente `--include-selection`). Para uma execução isolada:
   `python -m tlsel.cli.run --dataset bloodmnist --scenario frac10 --technique ft --seed 0`.
   Use `--force` para refazer execuções que já existem em `results/`, ou aponte
   `RESULTS_ROOT` para uma pasta vazia.
5. **Análises:** `make analysis RESULTS=<pasta>` e os notebooks 02 e 03, como no nível 1.

**Custo:** a soma do tempo de treino registrado nos JSON é de cerca de 12 horas de GPU para os
180 treinos principais e 7,5 horas para a busca de LR, sem contar a seleção e o carregamento
dos dados.

### O que esperar ao refazer

- **Mesma configuração em todos os treinos:** os 180 JSON dos treinos principais têm o mesmo
  `config_hash` (`dc4cfde9028c`). Cada JSON também registra o commit usado (`git_commit`),
  a versão do PyTorch e o dispositivo.
- **Sem mudança no método durante os treinos:** a tag `v1-protocolo` não chegou a ser
  criada, e os JSON têm `git_commit` diferentes porque o salvamento automático fazia um commit
  por execução. A única mudança em `src/` depois do início dos treinos foi o
  `persistent_workers` no Windows (`DECISOES.md`, 2026-10-31), que não altera o método.
- **Determinismo:** as seeds fixam a amostragem dos dados, a inicialização e a ordem dos
  batches (`random`, `numpy` e `torch` fixados, cuDNN determinístico, `torch.Generator` e
  `worker_init_fn` nos DataLoaders). Mesmo assim, **o determinismo total em GPU não é
  garantido**: algumas operações de convolução e a precisão mista podem gerar pequenas
  diferenças entre execuções.
- **Ambientes diferentes:** os treinos rodaram em GPUs e versões do PyTorch diferentes
  (RTX 5070 Ti local com PyTorch 2.14.1; Tesla T4 no Colab com PyTorch 2.11.0 e 2.14.1).
  Ao refazer, espere números próximos, mas não idênticos; o tempo de treino depende do
  hardware.

Ambiente de cada pessoa e checklist completo: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Requisitos e instalação

- Python 3.10 ou superior (`requirements.txt` para uso local; `requirements-colab.txt` no
  Colab, sem `torch` e `torchvision`, que já vêm instalados).
- GPU para refazer os treinos; os testes, o smoke test e as análises rodam em CPU.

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
| `analysis.stats` | `summary_stats` (média, desvio, IC 95%) e `wilcoxon` (com Holm), em CSV e LaTeX; `h2_std.csv` (desvio entre seeds) |
| `analysis.p2_metrics` | `p2_summary` (acerto, posição e regret da seleção), `p2_per_seed` e `p2_stage_frequency` |
| `analysis.plots` | Figuras 1 a 5 do artigo (PDF e PNG) |
| `analysis.errors` | matrizes de confusão (`errors_cm_*`), `errors_per_class_f1` e `errors_top_confusions` |

As tabelas ficam em `<results-root>/tables/`. Resultados fictícios ficam só em
`results_fake/`, que está no `.gitignore`.

Estas tabelas saem **só dos notebooks**, não do `make analysis`:

| Notebook | Tabelas |
|---|---|
| [`02_analise_P1.ipynb`](notebooks/02_analise_P1.ipynb) | `tabela_principal_f1` (Tabela 1, CSV e LaTeX), `h1_lp_vs_ft.csv`, `ancora_medmnist.csv`, `custo_treino.csv` e `numeros_P1.md` |
| [`03_analise_P2_erros.ipynb`](notebooks/03_analise_P2_erros.ipynb) | `p2_correlacao_escore_f1.csv`, `p2_diagnostico_escores.csv`, `p2_posthoc_criterios.csv`, `errors_flowers_piores_classes.csv`, `errors_top_confusions_nomes.csv` e `numeros_P2.md` |

O [`01_analysis.ipynb`](notebooks/01_analysis.ipynb) foi substituído pelos notebooks 02 e 03
e agora só serve para testar as análises com dados fictícios.

## Estrutura

```
configs/        default.yaml (hiperparâmetros), owners.yaml (responsáveis), lr/ (LR por técnica)
src/tlsel/      código comum: dados, modelo, técnicas, treino, seleção, resultados, CLI
analysis/       agregação, estatística, métricas da P2, gráficos e erros
experiments/    plan.csv gerado por tlsel.cli.plan e pip freeze dos ambientes
results/        resultados reais (versionados) e tables/ (tabelas do artigo)
figures/        figuras do artigo (versionadas)
notebooks/      colab_runner, verificação dos dados e análises
tests/          testes automatizados (CPU, sem download)
guias/          passo a passo de cada pessoa do grupo
```

---

## Organização do trabalho do grupo

Esta parte registra como o grupo dividiu e executou o trabalho. Não é necessária para
reproduzir os resultados.

### Fase de treino (quatro pessoas)

| Pessoa | Técnicas que treinou | Outras responsabilidades |
|---|---|---|
| A | `scratch`, `lp`, `stages_34` | Notebook de verificação dos dados; checklist de reprodutibilidade |
| B | `ft`, `lpft` | Baseline inicial no BloodMNIST `frac100` comparado ao MedMNIST |
| C | `stages_12`, `stages_23` e seleção automática (`warmup` e `random_head`) | Análise de erros; interpretação da P2/H3 |
| D | `stages_13`, `stages_14`, `stages_24` | Agregação, estatística e gráficos; plano de experimentos |

O mapeamento fica em [`configs/owners.yaml`](configs/owners.yaml); os scripts de lote leem
esse arquivo. Os treinos terminaram em 12/11.

Fluxo seguido por cada pessoa:

1. **Fase 0 (grupo):** revisar os valores marcados com "Fase 0" em
   [`configs/default.yaml`](configs/default.yaml) e as decisões em [`DECISOES.md`](DECISOES.md)
   e rodar `make test` e `make smoke`.
2. **Busca de LR:** `python -m tlsel.cli.lr_search --owner <letra>`. Cada técnica grava
   o próprio `configs/lr/<tecnica>.yaml`, então ninguém edita o arquivo de outra pessoa.
   Sem esse arquivo, os treinos principais falham com uma mensagem pedindo a busca (ou `--lr`).
3. **Treinos:** `python -m tlsel.cli.run_batch --owner <letra>` (a Pessoa C acrescenta
   `--include-selection`). Execuções concluídas são puladas.
4. **Envio dos resultados:** com `--autosave` (ligado no notebook do Colab), cada resultado
   é enviado ao GitHub assim que a execução termina.
5. **Status:** `python -m tlsel.cli.status` mostra o que falta para cada pessoa.

Guia passo a passo: [`GUIA_PASSO_A_PASSO.md`](GUIA_PASSO_A_PASSO.md) (completo) e
[`guias/`](guias/) (um guia por pessoa).

### Uso no Google Colab

[`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb): troque a letra em `OWNER` e
rode as células em ordem. O notebook monta o Drive e aponta `DATA_ROOT` para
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

### Análise e artigo (três pessoas)

| Pessoa | Papel | Ferramenta | Entrega |
|---|---|---|---|
| Pessoa 1 | Análise da P1 (H1 e H2) | [`notebooks/02_analise_P1.ipynb`](notebooks/02_analise_P1.ipynb) | Tabela 1, Figuras 1 a 3, comparação com o MedMNIST, `results/tables/numeros_P1.md` e o rascunho dos resultados da P1 |
| Pessoa 2 | Análise da P2 (H3) e análise de erros | [`notebooks/03_analise_P2_erros.ipynb`](notebooks/03_analise_P2_erros.ipynb) | Tabela 2, Figuras 4 e 5, matrizes de confusão, `results/tables/numeros_P2.md` e o rascunho dos resultados da P2, dos erros e da discussão da H3 |
| Pessoa 3 | Artigo | Projeto no Overleaf (link no topo deste README) | Introdução, trabalhos relacionados, dados, método, discussão, conclusão e a versão final |

Os notebooks 02 e 03 leem só `results/` (sem GPU, Drive nem download), clonam o repositório
sozinhos no Colab com o token dos Secrets (`GITHUB_TOKEN`) e enviam ao GitHub **só os
arquivos do próprio dono**, então as duas pessoas podiam rodar ao mesmo tempo sem conflito.

**Andamento:** o notebook 02 (P1) foi rodado e enviado em 24/11 e o notebook 03 (P2 e erros),
em 25/11. O artigo é escrito no Overleaf, com entrega em 30/11. Passo a passo:
[`guias/PLANO_FINAL_3_PESSOAS.md`](guias/PLANO_FINAL_3_PESSOAS.md).

### Registro de decisões

Toda decisão metodológica (ou mudança de valor do config) está em
[`DECISOES.md`](DECISOES.md), com data, decisão, motivo e responsável. Depois do início dos
treinos, mudanças em `data.py`, `models.py`, `techniques.py` ou `train.py` só podiam ser
feitas com aviso ao grupo e registro no `DECISOES.md`, porque poderiam invalidar resultados
já obtidos.
