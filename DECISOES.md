# Registro de decisões metodológicas

Toda decisão que afeta o protocolo experimental entra aqui. Ao confirmar uma decisão na Fase 0,
troque "A confirmar na Fase 0" por "Confirmada" e atualize a data. Mudanças no código comum
(`data.py`, `models.py`, `techniques.py`, `train.py`) depois do início dos treinos também devem
ser registradas, com aviso ao grupo.

## Decisões do desenho do projeto

| Data | Decisão | Motivo | Responsável |
|---|---|---|---|
| 2026-10-26 | **A confirmar na Fase 0.** A norma relativa do gradiente é medida depois de um aquecimento curto da cabeça (linear probing por `selection.warmup_epochs` épocas). A medição com a cabeça recém-inicializada (`random_head`) é mantida como ablação. | Com a cabeça aleatória, o gradiente reflete sobretudo o erro de uma cabeça sem sentido, e não a utilidade de cada estágio (recomendação do professor). | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** Há duas referências manuais: estágios 3 e 4 (`stages_34`) e estágios 1 e 2 (`stages_12`). | `stages_34` é a prática comum; `stages_12` pode vencer em mudanças de baixo nível, como textura e cor das células do BloodMNIST. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** A P2 é avaliada em cada par (cenário, seed), com taxa de acerto, posição da escolha entre as 6 combinações e regret. | Um único caso não permite concluir nada sobre a seleção. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** Busca de LR com 3 valores por técnica e dataset, 1 seed (seed 0), no cenário com menos dados (`flowers102/k5` e `bloodmnist/frac10`), escolhendo o maior F1 macro na validação. | Comparação justa entre técnicas com custo computacional baixo. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** A seed controla a amostragem dos dados e a inicialização. No Flowers102, treino e validação oficiais são juntados e repartidos por classe a cada seed. São 5 seeds nos cenários pequenos e 3 no BloodMNIST com 100%. | A variância entre seeds deve incluir a escolha dos dados, que domina com poucos exemplos; o BloodMNIST completo é caro e varia pouco. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** Normalização com média e desvio padrão do ImageNet em todas as técnicas, inclusive no treino do zero. | Manter as condições de entrada iguais entre as técnicas. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** As BatchNorm das partes congeladas ficam em modo `eval()` durante o treino. | Sem isso, as estatísticas de média e variância mudariam mesmo com os pesos congelados. | Grupo |
| 2026-10-26 | **A confirmar na Fase 0.** Testes de Wilcoxon pareados agrupando os pares de todos os cenários de um mesmo dataset (8 pares no BloodMNIST e 10 no Flowers102), com correção de Holm. | Com 5 seeds, o teste em um cenário isolado não consegue atingir significância. | Grupo |

## Decisões tomadas na geração do esqueleto (não previstas no brief)

| Data | Decisão | Motivo | Responsável |
|---|---|---|---|
| 2026-10-26 | **A confirmar na Fase 0.** No `lpft`, a busca de LR varre o LR da fase 2 (grade padrão `[1e-4, 1e-3, 1e-2]`); a fase 1 usa o valor fixo `lpft.lp_lr`. Sugestão: depois da busca do `lp`, igualar `lpft.lp_lr` ao LR escolhido para o `lp` em cada dataset. | O plano prevê uma única busca de 3 valores por técnica (60 no total), e o brief diz que o LR buscado é o da fase 2. | Claude Code |
| 2026-10-26 | **A confirmar na Fase 0.** No `lpft`, a fase 2 tem o mesmo número máximo de épocas das outras técnicas; as `lpft.lp_epochs` épocas da fase 1 são adicionais. Os campos `epochs_run` e `best_epoch` do JSON se referem à fase 2. | Dar à fase de ajuste completo o mesmo orçamento do `ft`. A alternativa (descontar a fase 1) também é defensável. | Claude Code |
| 2026-10-26 | No teste de Wilcoxon, "melhor combinação" é a combinação `stages_*` com maior F1 médio no cenário (escolha fixa por cenário, a posteriori). No `p2_metrics`, o regret usa a melhor combinação em cada seed, como pedido no brief. | Comparar com a melhor por seed tornaria todas as diferenças não positivas por construção. | Claude Code |
| 2026-10-26 | A família da correção de Holm é a tabela inteira de comparações (os dois datasets juntos). | Escolha mais conservadora. | Claude Code |
| 2026-10-26 | Na seleção, o aquecimento usa as transformações de treino; a medição do gradiente usa as de validação (`selection.augment: false`) e batches embaralhados com a seed. O aquecimento também usa cosine annealing. | Medição sem ruído de augmentation e com várias classes em cada batch (os índices são ordenados por classe). | Claude Code |
| 2026-10-26 | No JSON da seleção, `random_head` grava `warmup_epochs: 0` e `warmup_lr: null`; foram acrescentados os campos `augment` e `device`. | Deixar explícito que não houve aquecimento. | Claude Code |
| 2026-10-26 | O F1 macro usa o `f1_score` do scikit-learn com `average="macro"` e `zero_division=0`. Empates: o early stopping exige melhora estrita; na busca de LR, vence o primeiro valor da grade; no ranking da seleção, vale a ordem dos estágios. | Regras determinísticas e documentadas. | Claude Code |
| 2026-10-26 | Nos `_preds.npz`, as probabilidades são gravadas em `float16` e os rótulos em `int16`. | O teste do Flowers102 tem 6.149 x 102 probabilidades por execução; em `float32`, as 100 execuções do Flowers102 passariam de 200 MB no git. | Claude Code |
| 2026-10-26 | O dataset `fake` usa pesos aleatórios (`use_pretrained_weights: false`) e imagens sintéticas próprias (cor média por classe e ruído), não o `FakeData` do torchvision. | Testes e smoke sem nenhum download, com rótulos balanceados e determinísticos. | Claude Code |
| 2026-10-26 | Modo smoke: sem `configs/lr/<tecnica>.yaml`, usa `smoke.default_lr`; os LRs do smoke ficam em `results_smoke/lr/`; a avaliação também é limitada a poucos batches; `run_batch --smoke` roda só a primeira seed de cada cenário. Foi criado o comando `tlsel.cli.smoke`, usado por `make smoke` e `make smoke-real`. | O smoke não pode alterar `configs/lr/` nem `results/` e precisa ser rápido. | Claude Code |
| 2026-10-26 | No notebook do Colab, o commit vem antes do `git pull --rebase` (o brief listava o pull primeiro). | O rebase recusa rodar com arquivos versionados modificados, como `configs/lr/*.yaml`. | Claude Code |
| 2026-10-26 | Os rótulos do Flowers102 são lidos do atributo `_labels` do torchvision. | Evita abrir todas as imagens só para saber os rótulos. Se uma versão futura do torchvision mudar esse atributo, `data.py` precisa de ajuste. | Claude Code |
| 2026-10-26 | Foram acrescentados os módulos `runner.py` (execução completa de um treino) e `planning.py` (lista de execuções), além de `cli/common.py` e `cli/smoke.py`. | Evitar duplicar a mesma lógica entre `run`, `run_batch`, `lr_search`, `plan`, `status` e as análises. | Claude Code |
| 2026-10-26 | As tabelas das análises ficam em `<results-root>/tables/`; no `make analysis-fake`, as figuras ficam em `results_fake/figures/` (e não em `figures/`). | Não misturar figuras fictícias com as do artigo. | Claude Code |
| 2026-10-26 | Os resultados fictícios do Flowers102 usam um teste de 10 imagens por classe (1.020). | Manter `results_fake/` pequeno; não afeta os resultados reais. | Claude Code |
