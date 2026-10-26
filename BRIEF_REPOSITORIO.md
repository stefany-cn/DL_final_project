# Brief para gerar o repositório do projeto final

> **Como usar este arquivo:** coloque este arquivo na raiz de uma pasta vazia (ou de um repositório recém-criado no GitHub) e peça ao Claude Code:
> "Leia o arquivo BRIEF_REPOSITORIO.md e gere o esqueleto completo do repositório conforme descrito. Ao final, rode os testes e o smoke test e me diga o que ficou pendente."

---

## 0. Instruções para o Claude Code

Você vai criar o esqueleto de um repositório de pesquisa em aprendizado profundo (PyTorch) para um trabalho de disciplina de pós-graduação. O grupo tem 4 pessoas, identificadas como **Pessoa A, B, C e D**, e cada uma vai rodar os próprios experimentos na sua conta do Google Colab. O repositório precisa:

1. Ter um **código comum** (dados, modelo, treino, avaliação) correto, simples e bem testado, porque todos os experimentos dependem dele.
2. Permitir que cada pessoa rode **só os seus experimentos**, de forma independente, retomando de onde parou se o Colab desconectar.
3. Salvar cada resultado em **um arquivo próprio**, num formato fixo, para que ninguém sobrescreva o trabalho de outra pessoa e não haja conflitos no git.
4. Ter **scripts de análise** que funcionem desde já com resultados fictícios e, depois, com os reais.

Regras gerais:

- **Não rode os experimentos completos** e **não gere nem faça commit de resultados inventados** na pasta `results/`. Resultados fictícios só podem existir em `results_fake/`, que deve estar no `.gitignore`.
- Código, nomes de variáveis, funções e arquivos em **inglês**. Comentários, docstrings, README e demais documentos em **português do Brasil**, com gramática e acentuação corretas.
- Nos textos, **não use travessão nem meia-risca**. Use hífen, dois-pontos, vírgulas ou parênteses.
- Todo hiperparâmetro deve vir do arquivo de configuração, nunca fixo no código. Os valores marcados como "a confirmar na Fase 0" são padrões sugeridos que o grupo pode mudar.
- Priorize clareza sobre abstração. Este é um projeto pequeno; evite frameworks extras (nada de Lightning, Hydra, W&B etc.).
- Ao final, rode `pytest` e o smoke test (seção 12) e informe o resultado.

---

## 1. Contexto do projeto

**Título:** Quais camadas ajustar? Comparação de técnicas de transfer learning e uma estratégia de seleção automática de blocos para classificação de imagens com poucos dados.

**Disciplina:** Aprendizado Profundo, UFRGS. A entrega final é um artigo científico com link para este repositório.

### Objetivos

1. Comparar de forma controlada quatro configurações de treino (treino do zero, linear probing, fine-tuning completo e LP-FT) em dois datasets, um de domínio próximo e outro de domínio distante do ImageNet, com diferentes quantidades de dados.
2. Propor e avaliar uma modificação: escolher automaticamente, antes do treino, quais 2 dos 4 estágios residuais da ResNet-18 devem ser ajustados, com base na norma relativa do gradiente.

### Perguntas de pesquisa

- **P1:** Como o desempenho das técnicas de transfer learning varia com a distância entre o domínio de destino e o ImageNet e com a quantidade de dados de treino?
- **P2:** Escolher automaticamente quais blocos ajustar, com base no gradiente medido em poucos batches, alcança o desempenho da melhor escolha possível com menos parâmetros treináveis?

### Hipóteses

- **H1:** No Flowers102 (domínio próximo), o linear probing fica próximo do fine-tuning completo; no BloodMNIST (domínio distante), o fine-tuning completo supera claramente o linear probing.
- **H2:** O LP-FT iguala ou supera o fine-tuning completo, com maior estabilidade entre seeds (menor desvio padrão), principalmente com poucos dados.
- **H3:** A seleção automática de blocos supera as escolhas manuais (os 2 últimos estágios e os 2 primeiros estágios) e a escolha aleatória, aproximando-se da melhor combinação encontrada por busca exaustiva.

### Recomendações do professor já incorporadas no desenho

- A medição do gradiente é feita **depois de um aquecimento curto da cabeça** (linear probing por poucas épocas), para que o sinal não reflita só o erro de uma cabeça aleatória. A medição com a cabeça recém-inicializada é mantida como **ablação**.
- Há **duas referências manuais**: estágios 3 e 4 (prática comum) e estágios 1 e 2 (que podem vencer em mudanças de baixo nível, como textura e cor das células).
- A P2 é avaliada em **cada par (cenário, seed)**, e não em um único caso.
- **Busca mínima de learning rate** para cada técnica, para a comparação ser justa.
- A **seed controla a amostragem dos dados e a inicialização**, não só a inicialização. Todas as imagens são normalizadas com média e desvio padrão do ImageNet.

---

## 2. Datasets e cenários

### Flowers102 (domínio próximo ao ImageNet)

- Acesso: `torchvision.datasets.Flowers102(root, split="train" | "val" | "test", download=True)`.
- 102 classes. Divisão oficial: 1.020 imagens de treino (10 por classe), 1.020 de validação (10 por classe) e 6.149 de teste.
- **Amostragem por seed:** para cada seed, juntar treino e validação oficiais (20 imagens por classe) e, separadamente em cada classe, embaralhar com a seed e dividir em 10 para treino e 10 para validação.
- **Cenários:**
  - `k10`: as 10 imagens de treino por classe (1.020 no total).
  - `k5`: as 5 primeiras das 10 imagens de treino por classe (510 no total). A validação é a mesma do `k10` para aquela seed.
- O **teste oficial é sempre o mesmo**, para qualquer seed e cenário.

### BloodMNIST (domínio distante do ImageNet)

- Acesso: biblioteca `medmnist` (versão 3 ou superior), `medmnist.BloodMNIST(split="train" | "val" | "test", size=224, download=True, root=...)`. Os rótulos vêm com formato `(N, 1)` e precisam ser convertidos para inteiros.
- 8 classes de células sanguíneas. Divisão oficial: 11.959 imagens de treino, 1.712 de validação e 3.421 de teste. Resolução de 224 x 224, RGB.
- **Cenários:**
  - `frac10`: 10% do treino oficial, com amostragem **estratificada por classe** usando a seed.
  - `frac100`: o treino oficial completo (a seed afeta só a inicialização e a ordem dos batches).
- A validação e o teste oficiais são sempre os mesmos.

### Dataset sintético para testes

Implemente também um dataset `fake` (por exemplo, com `torchvision.datasets.FakeData`, 4 classes, imagens 224 x 224, poucas dezenas de amostras), com cenários `tiny`, para testes automáticos e smoke test sem download.

### Pré-processamento (a confirmar na Fase 0)

O mesmo para todos os datasets e técnicas:

- **Treino:** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip()`, `ToTensor()`, `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
- **Validação e teste:** `Resize(256)`, `CenterCrop(224)`, `ToTensor()`, mesma normalização.
- A normalização do ImageNet também é usada no treino do zero, para manter as condições iguais.

### Download e cache

Os dados devem ser baixados em um diretório definido pela variável de ambiente `DATA_ROOT` (padrão: `./data`). No Colab, o README deve orientar a apontar `DATA_ROOT` para uma pasta do Google Drive, para não baixar de novo a cada sessão. A pasta `data/` deve estar no `.gitignore`.

---

## 3. Modelo e técnicas

Arquitetura única: **ResNet-18 do torchvision**. Pesos pré-treinados: `ResNet18_Weights.IMAGENET1K_V1`. A camada `fc` é sempre substituída por uma nova `nn.Linear(512, num_classes)`.

Nomes dos estágios no torchvision: `conv1` e `bn1` (stem), `layer1`, `layer2`, `layer3`, `layer4` (os 4 estágios residuais) e `fc` (cabeça).

### Técnicas (identificadores usados em todo o código)

| ID | Técnica | Pesos iniciais | O que é treinado |
|---|---|---|---|
| `scratch` | Treino do zero | Aleatórios | Toda a rede |
| `lp` | Linear probing | ImageNet | Apenas `fc` |
| `ft` | Fine-tuning completo | ImageNet | Toda a rede |
| `lpft` | LP-FT | ImageNet | Fase 1: apenas `fc`. Fase 2: toda a rede, partindo da cabeça treinada na fase 1 |
| `stages_12` | Estágios 1 e 2 | ImageNet | `layer1`, `layer2` e `fc` |
| `stages_13` | Estágios 1 e 3 | ImageNet | `layer1`, `layer3` e `fc` |
| `stages_14` | Estágios 1 e 4 | ImageNet | `layer1`, `layer4` e `fc` |
| `stages_23` | Estágios 2 e 3 | ImageNet | `layer2`, `layer3` e `fc` |
| `stages_24` | Estágios 2 e 4 | ImageNet | `layer2`, `layer4` e `fc` |
| `stages_34` | Estágios 3 e 4 | ImageNet | `layer3`, `layer4` e `fc` |

Detalhes importantes de implementação:

- Nas técnicas com partes congeladas (`lp`, `stages_*` e fase 1 do `lpft`), o stem e os estágios congelados devem ter `requires_grad=False` **e** suas camadas de BatchNorm devem ficar em **modo `eval()`** durante o treino, para que as estatísticas de média e variância não mudem. Implemente isso de forma que `model.train()` não desfaça esse comportamento (por exemplo, sobrescrevendo `train()` num wrapper ou reaplicando `eval()` nos módulos congelados a cada época).
- O otimizador deve receber **apenas os parâmetros treináveis**.
- Os estágios treináveis devem ser descritos por uma lista (por exemplo, `["layer3", "layer4", "fc"]`), gerada a partir do ID da técnica, para que adicionar uma nova combinação seja trivial.
- Registrar em cada resultado o número de parâmetros treináveis e o total.
- No `lpft`, a fase 1 usa o learning rate e o número de épocas configurados em `lpft.lp_lr` e `lpft.lp_epochs`; a fase 2 usa o learning rate da técnica (o que é buscado na busca de LR). O early stopping vale apenas para a fase 2.

### Seleção automática de blocos (proposta do grupo)

Implemente em um módulo próprio (`selection.py`) uma função que, para um dataset, cenário e seed, mede um escore por estágio e escolhe os 2 estágios com maior escore.

Procedimento:

1. Carregar a ResNet-18 pré-treinada com a nova cabeça (inicializada com a seed).
2. **Variante `warmup` (principal):** treinar só a cabeça por `selection.warmup_epochs` épocas, com o backbone congelado e o learning rate `selection.warmup_lr`. **Variante `random_head` (ablação):** pular este passo.
3. Colocar a rede em modo `eval()` (para não alterar as estatísticas da BatchNorm), habilitar o gradiente de todos os parâmetros e, para `selection.n_batches` batches do conjunto de treino (sem augmentation aleatória, ou com a mesma do treino, a definir no config), calcular a perda e o gradiente.
4. Para cada estágio `layer1` a `layer4`, calcular a **norma relativa do gradiente**: norma L2 do gradiente de todos os parâmetros do estágio dividida pela norma L2 dos pesos do estágio. Calcular por batch e fazer a média entre os batches.
5. Ordenar os estágios pelo escore e escolher os 2 maiores. Converter para o ID da técnica correspondente (por exemplo, `layer2` e `layer4` viram `stages_24`).
6. Salvar um JSON com os escores, o ranking, a técnica escolhida e os parâmetros usados.

A seleção **não treina nada além da cabeça de aquecimento**. A avaliação da escolha é feita depois, comparando com os resultados das 6 combinações `stages_*`, que são treinadas de qualquer forma. Por isso, as duas variantes não geram treinos extras.

---

## 4. Protocolo experimental

### Seeds

- Cenários com poucos dados (`flowers102/k5`, `flowers102/k10`, `bloodmnist/frac10`): seeds `[0, 1, 2, 3, 4]`.
- `bloodmnist/frac100`: seeds `[0, 1, 2]`.
- A mesma seed gera o mesmo subconjunto de dados para todas as técnicas (comparação pareada).
- Fixar `random`, `numpy` e `torch` (CPU e CUDA), usar `torch.backends.cudnn.deterministic = True` e `benchmark = False`, e passar um `torch.Generator` com a seed e um `worker_init_fn` para os DataLoaders. Documentar no README que o determinismo total em GPU não é garantido.

### Treino (a confirmar na Fase 0)

| Parâmetro | Valor padrão sugerido |
|---|---|
| Otimizador | SGD, momentum 0,9, weight decay 1e-4 |
| Agendador | Cosine annealing até o número máximo de épocas |
| Batch size | 64 |
| Épocas máximas | Flowers102: 50; BloodMNIST `frac10`: 30; BloodMNIST `frac100`: 15 |
| Early stopping | Paciência de 8 épocas, monitorando o F1 macro na validação; restaurar os melhores pesos antes de avaliar no teste |
| Precisão mista | Ligada em GPU (`torch.autocast` + `GradScaler`), desligada em CPU |
| `num_workers` | 2 (padrão do Colab) |
| `lpft.lp_epochs` | 10 |
| `lpft.lp_lr` | 1e-2 |
| `selection.warmup_epochs` | 3 |
| `selection.warmup_lr` | 1e-2 |
| `selection.n_batches` | 10 |

O número máximo de épocas é o mesmo para todas as técnicas dentro de um cenário, inclusive para o treino do zero.

### Busca de learning rate

- Para cada técnica e cada dataset: testar 3 valores, com 1 seed (seed 0), no cenário com menos dados (`flowers102/k5` e `bloodmnist/frac10`), e escolher o valor com maior F1 macro na **validação**.
- Grades sugeridas (a confirmar na Fase 0): `lp` e fase 1 do `lpft`: `[1e-3, 1e-2, 1e-1]`; demais técnicas: `[1e-4, 1e-3, 1e-2]`.
- Os resultados da busca ficam em `results/lr_search/` e o valor escolhido é gravado em **um arquivo por técnica**: `configs/lr/<technique>.yaml`, com uma chave por dataset. Assim, cada pessoa só edita os arquivos das próprias técnicas. O script de busca deve poder gravar esse arquivo automaticamente.
- Se `configs/lr/<technique>.yaml` não existir, os treinos principais devem falhar com uma mensagem clara pedindo para rodar a busca antes (ou aceitar `--lr` explícito).

### Métricas registradas

Acurácia e F1 macro no teste; F1 macro e acurácia na validação; número de parâmetros treináveis e total; tempo de treino; número de épocas rodadas e melhor época.

---

## 5. Divisão de responsabilidades (quem roda o quê)

| Pessoa | Técnicas que treina | Outras responsabilidades no código |
|---|---|---|
| A | `scratch`, `lp`, `stages_34` | Notebook de verificação dos dados; checklist de reprodutibilidade |
| B | `ft`, `lpft` | Baseline inicial no BloodMNIST `frac100` comparado ao MedMNIST |
| C | `stages_12`, `stages_23` + seleção automática (`warmup` e `random_head`) | Análise de erros; interpretação da P2/H3 |
| D | `stages_13`, `stages_14`, `stages_24` | Scripts de agregação, estatística e gráficos; plano de experimentos |

Esse mapeamento deve ficar em `configs/owners.yaml`, e não espalhado no código. Os scripts de lote usam esse arquivo para saber quais execuções pertencem a cada pessoa.

---

## 6. Formato dos resultados

Cada execução grava **seus próprios arquivos**. Nunca use um CSV compartilhado que várias pessoas escrevam ao mesmo tempo.

### Treinos principais

Caminho: `results/runs/<dataset>/<scenario>/<technique>/seed<k>.json` e `seed<k>_preds.npz`.

Campos do JSON:

```json
{
  "owner": "B",
  "dataset": "bloodmnist",
  "scenario": "frac10",
  "technique": "ft",
  "trainable_modules": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"],
  "seed": 0,
  "lr": 0.001,
  "lpft_lp_lr": null,
  "lpft_lp_epochs": null,
  "optimizer": "sgd",
  "batch_size": 64,
  "max_epochs": 30,
  "epochs_run": 21,
  "best_epoch": 13,
  "val_acc": 0.0,
  "val_f1_macro": 0.0,
  "test_acc": 0.0,
  "test_f1_macro": 0.0,
  "n_trainable_params": 0,
  "n_total_params": 0,
  "train_time_s": 0.0,
  "n_train": 0,
  "n_val": 0,
  "n_test": 0,
  "device": "cuda",
  "torch_version": "x.y.z",
  "torchvision_version": "x.y.z",
  "git_commit": "abc1234",
  "config_hash": "...",
  "timestamp": "2026-11-06T14:00:00-03:00"
}
```

O arquivo `_preds.npz` guarda `y_true`, `y_pred` e `probs` (probabilidades por classe) do conjunto de teste, na ordem do dataset de teste.

### Busca de learning rate

Caminho: `results/lr_search/<dataset>/<technique>/lr<valor>.json`, com os mesmos campos acima.

### Seleção automática

Caminho: `results/selection/<dataset>/<scenario>/<variant>/seed<k>.json`:

```json
{
  "dataset": "bloodmnist",
  "scenario": "frac10",
  "seed": 0,
  "variant": "warmup",
  "scores": {"layer1": 0.0, "layer2": 0.0, "layer3": 0.0, "layer4": 0.0},
  "ranking": ["layer1", "layer3", "layer2", "layer4"],
  "selected_technique": "stages_13",
  "warmup_epochs": 3,
  "warmup_lr": 0.01,
  "n_batches": 10,
  "git_commit": "abc1234",
  "timestamp": "..."
}
```

### Retomada

Todo script de execução deve **pular execuções cujo JSON já existe** (a menos que se passe `--force`), para que seja possível rodar o lote de novo depois de uma desconexão do Colab sem repetir trabalho. O JSON só deve ser gravado ao final da execução (gravar em arquivo temporário e renomear), para que uma execução interrompida não pareça concluída.

### Onde os resultados ficam

O diretório raiz de resultados vem da variável de ambiente `RESULTS_ROOT` (padrão: `./results`). No Colab, a recomendação é gravar diretamente na pasta do repositório clonado e fazer commit e push ao fim de cada sessão (seção 11). Os arquivos JSON e NPZ são pequenos e **devem** ser versionados no git. Pesos de modelos **não** devem ser salvos por padrão (opção `--save-checkpoint` grava em `CHECKPOINT_ROOT`, fora do git).

---

## 7. Estrutura do repositório

```
.
├── README.md
├── DECISOES.md                 # registro de decisões metodológicas (modelo na seção 13)
├── REPRODUCIBILITY.md          # checklist de reprodutibilidade (modelo na seção 13)
├── BRIEF_REPOSITORIO.md        # este arquivo
├── requirements.txt            # dependências completas (uso local)
├── requirements-colab.txt      # sem torch/torchvision, que já vêm no Colab
├── pyproject.toml              # pacote instalável com `pip install -e .`
├── Makefile                    # atalhos: test, smoke, plan, status, analysis
├── .gitignore
├── configs/
│   ├── default.yaml            # todos os hiperparâmetros e cenários
│   ├── owners.yaml             # técnicas de cada pessoa
│   └── lr/                     # um arquivo por técnica, gerado pela busca de LR
├── src/tlsel/
│   ├── __init__.py
│   ├── config.py               # leitura do YAML e das variáveis de ambiente
│   ├── data.py                 # datasets, amostragem por seed, transforms, DataLoaders
│   ├── models.py               # ResNet-18, congelamento por lista de módulos, BN em eval
│   ├── techniques.py           # mapeamento ID da técnica -> módulos treináveis e pesos
│   ├── train.py                # loop de treino, early stopping, avaliação
│   ├── selection.py            # seleção automática de blocos
│   ├── results.py              # gravação/leitura dos JSON e NPZ, verificação do formato
│   ├── utils.py                # seeds, git commit, hash de config, tempo
│   └── cli/
│       ├── run.py              # uma execução
│       ├── run_batch.py        # todas as execuções de uma pessoa
│       ├── lr_search.py        # busca de learning rate
│       ├── select.py           # seleção automática
│       ├── plan.py             # gera experiments/plan.csv
│       └── status.py           # progresso por pessoa
├── analysis/
│   ├── aggregate.py            # junta todos os JSON em um CSV
│   ├── stats.py                # média, desvio, IC 95%, testes de Wilcoxon
│   ├── p2_metrics.py           # métricas da seleção automática
│   ├── plots.py                # gráficos do artigo
│   ├── errors.py               # matrizes de confusão e F1 por classe
│   └── make_fake_results.py    # gera resultados fictícios em results_fake/
├── experiments/
│   └── plan.csv                # gerado por `plan.py`
├── results/                    # resultados reais (versionados)
├── figures/                    # gráficos gerados (versionados)
├── notebooks/
│   ├── colab_runner.ipynb      # notebook único, parametrizado pela pessoa
│   ├── 00_data_check.ipynb     # verificação dos dados (Pessoa A)
│   └── 01_analysis.ipynb       # roda as análises e mostra tabelas e gráficos
└── tests/
    ├── test_data.py
    ├── test_models.py
    ├── test_selection.py
    ├── test_results.py
    └── test_analysis.py
```

Pode ajustar nomes internos se houver um bom motivo, mas mantenha os comandos da seção 8 e os formatos da seção 6.

---

## 8. Interface de linha de comando

Todos os comandos devem funcionar a partir da raiz do repositório depois de `pip install -e .`, e ter `--help` explicativo em português.

```bash
# Uma execução
python -m tlsel.cli.run --dataset bloodmnist --scenario frac10 --technique ft --seed 0
python -m tlsel.cli.run --dataset flowers102 --scenario k5 --technique lp --seed 3 --lr 0.01

# Todas as execuções de uma pessoa (pula as já concluídas)
python -m tlsel.cli.run_batch --owner B
python -m tlsel.cli.run_batch --owner B --dataset flowers102      # filtros opcionais
python -m tlsel.cli.run_batch --owner C --include-selection       # inclui as medições da seleção

# Busca de learning rate (grava configs/lr/<technique>.yaml)
python -m tlsel.cli.lr_search --technique ft --dataset bloodmnist
python -m tlsel.cli.lr_search --owner A                           # todas as técnicas da pessoa A

# Seleção automática
python -m tlsel.cli.select --dataset bloodmnist --scenario frac10 --seed 0 --variant warmup

# Planejamento e progresso
python -m tlsel.cli.plan                                          # gera experiments/plan.csv
python -m tlsel.cli.status                                        # concluídas/pendentes por pessoa

# Análises
python -m analysis.make_fake_results                              # dados fictícios em results_fake/
python -m analysis.aggregate --results-root results               # gera results/summary.csv
python -m analysis.stats --results-root results
python -m analysis.p2_metrics --results-root results
python -m analysis.plots --results-root results --out figures
python -m analysis.errors --results-root results --out figures
```

Opções comuns aos comandos de execução:

- `--smoke`: roda no máximo 1 época com poucos batches, para testar o pipeline. Os resultados de smoke vão para `results_smoke/` (no `.gitignore`), nunca para `results/`.
- `--force`: refaz execuções já concluídas.
- `--device`: `cuda` ou `cpu` (padrão: detecta automaticamente).

O `plan.py` deve gerar uma linha para cada execução prevista (busca de LR, treinos principais e seleção), com as colunas `owner, kind, dataset, scenario, technique, variant, seed, lr_value, status`. O `status.py` deve ler os arquivos existentes em `results/` e mostrar, por pessoa, quantas execuções estão concluídas e quantas faltam, e quais estão faltando.

Total esperado de execuções: 10 técnicas x 18 treinos principais = 180; busca de LR: 10 técnicas x 2 datasets x 3 valores = 60; seleção: 18 pares (cenário, seed) x 2 variantes = 36 medições.

---

## 9. Análises

Todas as análises devem funcionar com `--results-root results_fake` e, depois, com `--results-root results`, sem mudar código. Use pandas, scipy e matplotlib.

### `aggregate.py`

Lê todos os JSON de `runs/` e gera `summary.csv` (uma linha por execução) e uma verificação de completude (quais execuções do plano estão faltando).

### `stats.py`

- Para cada (dataset, cenário, técnica): média, desvio padrão e intervalo de confiança de 95% (distribuição t com n seeds) de `test_acc` e `test_f1_macro`. Gerar tabela em CSV e em LaTeX (`booktabs`), pronta para o artigo.
- Testes pareados de Wilcoxon, pareando por (cenário, seed). Como com 5 seeds o teste em um cenário isolado não consegue atingir significância, **agrupar os pares de todos os cenários de um mesmo dataset** (8 pares no BloodMNIST e 10 no Flowers102). Comparações a incluir: `lp` vs `ft`; `lpft` vs `ft`; `scratch` vs `ft`; seleção automática (cada variante) vs `stages_34`, vs `stages_12` e vs a melhor combinação. Aplicar correção de Holm e reportar p-valor bruto e corrigido.
- Para a H2, reportar também o desvio padrão entre seeds de `lpft` e `ft` por cenário.

### `p2_metrics.py`

Para cada (dataset, cenário, seed, variante), cruzar a técnica escolhida em `results/selection/` com os resultados das 6 combinações `stages_*` na mesma seed:

- **acerto:** a escolhida é a de maior `test_f1_macro` entre as 6;
- **posição:** posição da escolhida no ranking das 6 (1 a 6);
- **regret:** F1 da melhor menos F1 da escolhida;
- **referências:** F1 de `stages_34`, de `stages_12` e a média das 6 (escolha aleatória esperada).

Gerar uma tabela por (dataset, cenário, variante) com taxa de acerto, posição média e regret médio, e uma tabela de frequência de quais estágios foram escolhidos em cada dataset.

### `plots.py`

Gerar em PDF e PNG, em `figures/`:

1. F1 macro no teste por quantidade de dados, uma curva por técnica (com barras de erro), um painel por dataset.
2. F1 macro no teste em função do número de parâmetros treináveis (escala log), um ponto por técnica, um painel por cenário.
3. Desvio padrão entre seeds por técnica e cenário (para a H2).
4. Mapa de calor dos escores médios da seleção por estágio, para cada dataset e cenário (variante `warmup` e `random_head`).
5. F1 de cada uma das 6 combinações por cenário, destacando a escolhida pela seleção e as duas referências manuais.

Usar estilo limpo, fonte legível para artigo em duas colunas e as mesmas cores para cada técnica em todos os gráficos.

### `errors.py`

A partir dos arquivos `_preds.npz`: matriz de confusão normalizada (média entre seeds) e F1 por classe para `lp`, `ft`, `lpft`, a melhor combinação `stages_*` e a escolha automática, em cada dataset e cenário. Listar os 5 pares de classes mais confundidos em cada dataset. No Flowers102, com 102 classes, a matriz completa é ilegível: gerar a lista de pares e uma figura só com as 15 classes de pior F1.

### `make_fake_results.py`

Gera resultados fictícios plausíveis em `results_fake/`, cobrindo todo o plano (incluindo seleção e predições), com seed fixa, para desenvolver e testar as análises antes dos treinos reais.

---

## 10. Testes automatizados (`pytest`)

Todos devem rodar em CPU, sem download (usando o dataset `fake`), em poucos minutos:

- **Dados:** a amostragem é determinística para a mesma seed e diferente entre seeds; `k5` é subconjunto de `k10` na mesma seed; treino e validação não se sobrepõem; o teste é o mesmo para todas as seeds; o `frac10` é estratificado (proporções por classe próximas às do treino completo). Testar a lógica de amostragem com índices e rótulos sintéticos, sem depender do download.
- **Modelos:** para cada técnica, os módulos com `requires_grad=True` são exatamente os esperados; o número de parâmetros treináveis bate com o esperado; as BatchNorm congeladas permanecem em `eval()` depois de `model.train()`; os pesos congelados não mudam após um passo de otimização, e os treináveis mudam.
- **Seleção:** retorna 4 escores positivos, um ranking válido e uma técnica `stages_*` coerente com o ranking; é determinística para a mesma seed.
- **Resultados:** um JSON gerado tem todos os campos da seção 6; a retomada pula execuções concluídas; uma execução interrompida não deixa JSON final.
- **Análises:** todos os scripts de `analysis/` rodam sem erro sobre `results_fake/`.

---

## 11. Uso no Google Colab

Crie `notebooks/colab_runner.ipynb` com células nesta ordem, cada uma com uma explicação curta em português:

1. **Parâmetros:** `OWNER = "A"` (a pessoa troca a letra), `REPO_URL`, nome da branch.
2. **Verificar a GPU:** `!nvidia-smi` e aviso se estiver em CPU.
3. **Montar o Drive** e definir `DATA_ROOT` (por exemplo, `/content/drive/MyDrive/dl-projeto/data`) para os datasets ficarem em cache.
4. **Clonar ou atualizar o repositório** em `/content/<repo>` (se já existir, `git pull`).
5. **Instalar:** `pip install -r requirements-colab.txt` e `pip install -e .` (sem reinstalar torch).
6. **Configurar o git** para push usando um token do GitHub guardado nos **Secrets do Colab** (`from google.colab import userdata; userdata.get("GITHUB_TOKEN")`). Nunca escrever o token no notebook. Incluir instruções para criar um token fine-grained com permissão de escrita só neste repositório.
7. **Smoke test** rápido (`--smoke`) da pessoa.
8. **Busca de learning rate** das técnicas da pessoa (pula as já feitas).
9. **Treinos principais** da pessoa com `run_batch --owner $OWNER` (pula os já feitos). Para a Pessoa C, com `--include-selection`.
10. **Salvar o progresso:** `git pull --rebase`, `git add results/ configs/lr/`, commit com mensagem padronizada (`resultados: pessoa A, <data>`) e push. Como cada execução grava arquivos com caminho único, não deve haver conflito.
11. **Status:** `python -m tlsel.cli.status`.

Inclua no README uma orientação para rodar a célula 10 sempre antes de encerrar a sessão, e para usar o lote em partes (por exemplo, `--dataset flowers102` primeiro), já que o Colab gratuito desconecta.

Crie também `notebooks/00_data_check.ipynb` (distribuição de classes por cenário e seed, grade de imagens por classe já desnormalizadas, verificação de que o teste é fixo) e `notebooks/01_analysis.ipynb` (roda os scripts de `analysis/` e mostra as tabelas e figuras).

---

## 12. Instalação, execução local e smoke test

O README deve conter, em português:

- Visão geral do projeto (resumo da seção 1) e link para o artigo (deixar marcador).
- Requisitos: Python 3.10 ou superior; GPU recomendada.
- Instalação local:
  ```bash
  python -m venv .venv
  source .venv/bin/activate        # no Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  pip install -e .
  ```
- Variáveis de ambiente: `DATA_ROOT`, `RESULTS_ROOT`, `CHECKPOINT_ROOT`.
- Como rodar os testes: `make test` (ou `pytest`).
- Smoke test: `make smoke`, que roda, em CPU e com o dataset `fake`, uma execução de cada técnica, uma busca de LR curta e uma seleção de cada variante, gravando em `results_smoke/`. Deve terminar em poucos minutos.
- Smoke test com dados reais (opcional, faz download): `make smoke-real`.
- Fluxo de trabalho de cada pessoa (Fase 0, busca de LR, treinos, commit dos resultados, status).
- Como gerar as análises: `make analysis` e `make analysis-fake`.
- Tabela da divisão de responsabilidades (seção 5).
- Como registrar decisões no `DECISOES.md`.
- Regra: mudanças no código comum (`data.py`, `models.py`, `techniques.py`, `train.py`) depois do início dos treinos só com aviso ao grupo e registro no `DECISOES.md`, porque podem invalidar resultados já obtidos. Sugerir que o grupo crie uma tag git (`v1-protocolo`) quando o protocolo for congelado, e que cada JSON registre o commit usado.

`requirements.txt` sugerido (versões mínimas, sem fixar exatamente para não conflitar com o Colab): `torch`, `torchvision`, `medmnist>=3.0`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, `tqdm`, `pytest`. O `requirements-colab.txt` é igual, sem `torch` e `torchvision`.

O `Makefile` deve ter os alvos: `install`, `test`, `smoke`, `smoke-real`, `plan`, `status`, `analysis`, `analysis-fake`, `clean-smoke`.

---

## 13. Documentos de apoio

### `DECISOES.md`

Criar com uma tabela de colunas `Data | Decisão | Motivo | Responsável` e já preencher com as decisões abaixo, todas com o status "a confirmar na Fase 0":

- Medição do gradiente após aquecimento da cabeça, com a cabeça aleatória como ablação.
- Duas referências manuais: estágios 3 e 4 e estágios 1 e 2.
- Avaliação da P2 em cada par (cenário, seed), com taxa de acerto, posição e regret.
- Busca de LR com 3 valores, 1 seed, no cenário com menos dados, pelo F1 macro na validação.
- Seed controlando amostragem e inicialização; reembaralhamento de treino + validação no Flowers102; 5 seeds nos cenários pequenos e 3 no BloodMNIST com 100%.
- Normalização do ImageNet em todas as técnicas, inclusive no treino do zero.
- BatchNorm das partes congeladas em modo `eval()`.
- Wilcoxon agrupando os pares de todos os cenários de um mesmo dataset, com correção de Holm.

### `REPRODUCIBILITY.md`

Checklist com caixas de seleção (`- [ ]`) para: versões das bibliotecas registradas; seeds listadas; configs versionadas; comando para reproduzir cada tabela e figura; commit/tag do protocolo; hardware usado; onde estão os resultados brutos; o que não é determinístico.

---

## 14. Critérios de aceite

O trabalho do Claude Code está concluído quando:

- [ ] A estrutura da seção 7 existe e o pacote instala com `pip install -e .`.
- [ ] `pytest` passa em CPU, sem download.
- [ ] `make smoke` roda todas as técnicas, a busca de LR e as duas variantes da seleção no dataset `fake` e grava arquivos no formato da seção 6 em `results_smoke/`.
- [ ] `python -m analysis.make_fake_results` seguido de `make analysis-fake` gera tabelas e todas as figuras sem erro.
- [ ] `python -m tlsel.cli.plan` gera 276 linhas de execução (180 treinos, 60 buscas de LR e 36 seleções) e `status` mostra tudo pendente.
- [ ] `results/` está vazio (apenas `.gitkeep`), e `results_fake/`, `results_smoke/`, `data/` e checkpoints estão no `.gitignore`.
- [ ] README, `DECISOES.md` e `REPRODUCIBILITY.md` estão em português e sem travessão ou meia-risca.
- [ ] Os notebooks existem e têm as células da seção 11.

Ao terminar, informe: o que foi criado, o resultado dos testes e do smoke test, e qualquer ponto em que você precisou tomar uma decisão não prevista neste documento (registre também no `DECISOES.md`).
