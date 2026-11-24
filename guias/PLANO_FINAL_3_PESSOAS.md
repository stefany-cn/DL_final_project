# Guia passo a passo da reta final (3 pessoas)

Este guia diz a cada pessoa (1, 2 e 3) **o que fazer, em que ordem, em quais arquivos mexer e
como saber se deu certo** daqui até a entrega do artigo, em **30/11**. Você não precisa
entender o repositório inteiro. Leia as seções 1 a 4, depois só a **sua** seção (5A, 5B ou 5C)
e use as seções 6 a 11 quando precisar.

Sumário:

- [1. Leia isto primeiro](#1-leia-isto-primeiro)
- [2. O que os resultados mostram](#2-o-que-os-resultados-mostram)
- [3. Arquivos que ninguém deve alterar sozinho](#3-arquivos-que-ninguém-deve-alterar-sozinho)
- [4. Preparação (Pessoas 1 e 2, uma vez só)](#4-preparação-pessoas-1-e-2-uma-vez-só)
- [5A. Pessoa 1 (notebook da P1: H1 e H2)](#5a-pessoa-1-notebook-da-p1-h1-e-h2)
- [5B. Pessoa 2 (notebook da P2: H3 e análise de erros)](#5b-pessoa-2-notebook-da-p2-h3-e-análise-de-erros)
- [5C. Pessoa 3 (artigo)](#5c-pessoa-3-artigo)
- [6. Rotina de cada sessão no Colab](#6-rotina-de-cada-sessão-no-colab)
- [7. Rodar os notebooks no computador (opcional)](#7-rodar-os-notebooks-no-computador-opcional)
- [8. Problemas comuns](#8-problemas-comuns)
- [9. Checklists por data](#9-checklists-por-data)
- [10. Glossário](#10-glossário)
- [11. Pendências do repositório](#11-pendências-do-repositório)

### Calendário

| Data | Pessoa 1 | Pessoa 2 | Pessoa 3 |
|---|---|---|---|
| **ter 24/11** | Rodar o notebook 02 e enviar (Passos 1.1 a 1.3) | Rodar o notebook 03 e enviar (Passos 2.1 a 2.3) | Criar o documento do artigo; escrever a Introdução (Passos 3.1 e 3.2) |
| **qua 25/11** | Rascunho dos resultados da P1 (Passo 1.4) | Rascunho dos resultados da P2 e dos erros (Passo 2.4) | Trabalhos relacionados, Dados e Método (Passos 3.3 a 3.5) |
| **qui 26/11** | Fechar o `REPRODUCIBILITY.md` (Passo 1.5) | Rascunho da Discussão sobre a H3 (Passo 2.5) | Inserir tabelas e figuras; revisar os rascunhos (Passo 3.6) |
| **sex 27/11** | Revisar Discussão e Conclusão (Passo 1.6) | Revisar Método e Resultados da P1 (Passo 2.6) | Resumo, Discussão, limitações e Conclusão; **versão completa até a noite** (Passo 3.7) |
| **sáb 28/11** | Revisão cruzada | Revisão cruzada | Aplicar as correções; versão final (Passo 3.8) |
| **dom 29/11** | Folga (só se algo atrasou) | Folga (só se algo atrasou) | Link no README e tag do protocolo (Passo 3.9) |
| **seg 30/11** | | | **Entrega** (Passo 3.10) |

**Dois prazos travam os outros:**

- **24/11 à noite:** os notebooks 02 e 03 rodados e enviados. Sem as tabelas e as figuras, a
  Pessoa 3 não consegue montar os resultados.
- **25/11 à noite:** os rascunhos de resultados das Pessoas 1 e 2 no documento do artigo.

---

## 1. Leia isto primeiro

**Os experimentos acabaram.** As 282 execuções (180 treinos, 66 buscas de learning rate e 36
medições da seleção automática) estão no GitHub. Ninguém precisa treinar mais nada nem usar GPU.

Falta transformar os resultados em tabelas, figuras e texto. O trabalho está dividido em três
partes que andam **em paralelo**:

| Pessoa | Papel | Ferramenta | O que entrega |
|---|---|---|---|
| **Pessoa 1** | Análise da P1 (técnicas de transfer learning, H1 e H2) | `notebooks/02_analise_P1.ipynb` | Tabela 1, Figuras 1 a 3, `numeros_P1.md` e o rascunho dos resultados da P1 |
| **Pessoa 2** | Análise da P2 (seleção automática, H3) e análise de erros | `notebooks/03_analise_P2_erros.ipynb` | Tabela 2, Figuras 4 e 5, matrizes de confusão, `numeros_P2.md` e o rascunho dos resultados da P2, dos erros e da Discussão da H3 |
| **Pessoa 3** | Artigo | Documento do artigo (Overleaf ou Google Docs) | Todas as outras seções, a montagem e a versão final |

Preencham quem é quem:

- Pessoa 1: ____________
- Pessoa 2: ____________
- Pessoa 3: ____________

Cada tarefa deste guia vem marcada como "tarefa de rodar", "tarefa de conferir" ou "tarefa de
escrever".

**Como os notebooks funcionam.** Os notebooks 02 e 03 fazem tudo sozinhos: clonam o
repositório, rodam as análises, mostram as tabelas e as figuras com explicações, geram um
resumo com os números-chave e enviam ao GitHub. Não usam GPU, nem o Google Drive, nem baixam
os datasets: leem só os arquivos de `results/`. Cada um leva uns 5 minutos.

**Por que as Pessoas 1 e 2 não atrapalham uma à outra.** Cada notebook roda as análises numa
pasta temporária e copia para o repositório **só os arquivos do próprio dono**. As duas listas
de arquivos não têm nada em comum, então as duas pessoas podem rodar ao mesmo tempo, quantas
vezes quiserem, sem conflito no git.

**Onde fica o texto.** O texto do artigo **não** fica no repositório. Ele fica num documento
compartilhado do grupo (Overleaf ou Google Docs), criado pela Pessoa 3 no Passo 3.1. O
repositório guarda só as tabelas, as figuras e os resumos de números.

**Pastas e arquivos que alguém vai usar:**

- `notebooks/02_analise_P1.ipynb` e `notebooks/03_analise_P2_erros.ipynb`: os notebooks das
  Pessoas 1 e 2.
- `results/tables/`: as tabelas geradas (`.csv` para ler, `.tex` para colar no artigo) e os
  resumos `numeros_P1.md` e `numeros_P2.md`.
- `figures/`: as figuras do artigo (`.pdf` para o artigo, `.png` para olhar).
- `README.md`, `configs/default.yaml` e `DECISOES.md`: de onde a Pessoa 3 tira o Método.
- `REPRODUCIBILITY.md`: o checklist de reprodutibilidade (Pessoa 1).

O `notebooks/01_analysis.ipynb` foi **substituído** pelos notebooks 02 e 03. Ele continua no
repositório só para testar as análises com dados fictícios; ninguém precisa abri-lo.

**Termos técnicos.** Palavras como regret, Wilcoxon, Holm e pós-hoc estão explicadas no
Glossário (seção 10). Os termos do guia principal (commit, push, token, seed etc.) estão no
glossário de `GUIA_PASSO_A_PASSO.md`.

---

## 2. O que os resultados mostram

Leiam antes de escrever qualquer coisa. **Duas das três hipóteses não se confirmam.** Isso
não é um problema: um resultado negativo bem analisado vale tanto quanto um positivo, desde
que o artigo diga isso com clareza e explique o porquê.

| Hipótese | O que os dados mostram |
|---|---|
| **H1** (LP perto do FT no Flowers; FT bem melhor no Blood) | **Confirmada só em parte.** O FT vence o LP nos dois datasets, em 18 de 18 pares (cenário, seed). A distância é parecida nos dois: 6,0 a 6,6 pontos de F1 no Flowers e 5,4 a 7,9 no Blood. O LP não fica "perto" do FT no Flowers. |
| **H2** (LP-FT igual ou melhor que o FT, com menor desvio entre seeds) | **Não se confirma.** O LP-FT fica 0,2 a 1,8 ponto abaixo do FT em todos os cenários, e o desvio entre seeds dele é menor só em 1 de 4 cenários. |
| **H3** (a seleção automática supera as escolhas manuais) | **Não se confirma.** A seleção escolheu E1+E2 em **todas as 36 medições**, com e sem aquecimento. No Flowers, essa é a **pior** das 6 combinações (7 a 8 pontos abaixo de E3+E4). No Blood, todas as combinações ficam a cerca de 0,01 entre si, então errar custa pouco. |

**Por que a H3 falhou** (seção 7 do notebook 03): o escore da seleção, ‖gradiente‖ / ‖pesos‖,
cai do E1 ao E4 em 30 de 36 medições, e o E1 tem em média cerca de 2 vezes o escore do E4. O
critério favorece os estágios iniciais independentemente da tarefa. No Flowers, a correlação
entre o escore de cada combinação e o F1 real dela é de cerca de −0,85: o critério aponta para
o lado oposto. Esse é o achado central da Discussão.

**Outros pontos que o artigo precisa citar:**

- No Flowers, a melhor técnica é **E2+E4** (0,788 no k5 e 0,872 no k10), empatada com E3+E4 e
  acima do FT completo, com menos parâmetros treináveis.
- O treino do zero vai muito mal no Flowers (F1 de 0,25 a 0,36), mas fica perto do FT no
  BloodMNIST completo (0,988 contra 0,992).

---

## 3. Arquivos que ninguém deve alterar sozinho

Os experimentos acabaram, mas os resultados do artigo dependem destes arquivos. Se um deles
mudar, as tabelas e as figuras deixam de bater com o código.

| Arquivo | Por quê |
|---|---|
| `results/runs/`, `results/selection/`, `results/lr_search/` | São os resultados brutos de todas as execuções. |
| `analysis/` e `src/tlsel/` | Geram as tabelas e as figuras. |
| `configs/default.yaml` e `configs/lr/` | Definem o protocolo descrito no Método. |
| `notebooks/02_analise_P1.ipynb` e `notebooks/03_analise_P2_erros.ipynb` | Edite só a **célula 1** da sua cópia no Drive. |

Regras:

1. **Nunca** apague nem edite à mão arquivos dentro de `results/`, `results/tables/` ou
   `figures/`. Para mudar uma tabela ou figura, rode o notebook de novo.
2. Cada pessoa envia **só os próprios arquivos**. Os notebooks já fazem isso; não use
   `git add .` nem envie a pasta inteira por outro caminho.
3. Não use `--force` nem `git push --force`.
4. Se achar um erro num número ou numa figura, **avise o grupo** antes de mexer em qualquer
   coisa.

---

## 4. Preparação (Pessoas 1 e 2, uma vez só)

A Pessoa 3 não precisa desta seção. Ela não roda notebooks; só lê os arquivos no GitHub.

### Passo P.1. Conferir o acesso ao repositório

- **O que fazer:** confirmar que você ainda tem acesso de escrita ao repositório.
- **Onde:** `https://github.com/stefany-cn/DL_final_project`.
- **Como:** abra o endereço logada na sua conta do GitHub.
- **Como saber se deu certo:** a página abre e mostra o botão **Code** (verde).
- **Se der errado:** "404" ou "not found" significa que o convite de colaboradora não foi
  aceito ou foi removido. Peça para a dona do repositório (conta `stefany-cn`) convidar você
  de novo (guia principal, Passo P.0) e aceite o convite (Passo P.1 do guia principal).

### Passo P.2. Conferir ou recriar o token do GitHub

O token é a "senha" que o Colab usa para enviar os seus arquivos ao repositório.

- **O que fazer:** garantir que você tem um token válido. Se você apagou o token depois de
  19/11 (Passo P.7 do guia principal), crie outro.
- **Onde:** no GitHub, **Settings** > **Developer settings** > **Personal access tokens**.
- **Como:**
  - **Colaboradoras:** **Tokens (classic)** > **Generate new token (classic)**. **Note:**
    `colab-dl`. **Expiration:** **Custom**, até **01/12**. **Scopes:** marque **só** `repo`.
    Clique em **Generate token** e copie o token (começa com `ghp_`).
  - **Dona do repositório:** **Fine-grained tokens** > **Generate new token**, só este
    repositório, **Contents** com **Read and write**, validade até 01/12.
- **Como saber se deu certo:** o token aparece na lista com a validade escolhida.
- **Se der errado:** perdeu o token antes de copiar? Apague-o e gere outro. Ele só aparece uma
  vez.

### Passo P.3. Guardar o token nos Secrets do Colab

- **O que fazer:** guardar o token com o nome `GITHUB_TOKEN`, que é o nome que os notebooks
  procuram.
- **Onde:** em qualquer notebook aberto no Colab, barra lateral da esquerda, ícone de
  **chave** ("Secrets").
- **Como:** se o secret `GITHUB_TOKEN` já existe e o token não mudou, não faça nada. Se mudou,
  apague o antigo (lixeira) e clique em **Adicionar novo secret**. **Nome:** `GITHUB_TOKEN`.
  **Valor:** o token. Ative **Acesso ao notebook**.
- **Como saber se deu certo:** o secret aparece na lista com o acesso ativado.
- **Se der errado:** **nunca** cole o token dentro de uma célula. Se fez isso por engano,
  apague o token no GitHub e gere outro.

### Passo P.4. Abrir o seu notebook a partir do GitHub

- **O que fazer:** abrir o seu notebook no Colab e salvar uma cópia no Drive.
- **Onde:** https://colab.research.google.com
- **Como:**
  1. Menu **Arquivo** > **Abrir notebook** > aba **GitHub**.
  2. Marque **Incluir repositórios particulares** e autorize o Colab no GitHub se ele pedir.
  3. Escolha `stefany-cn/DL_final_project` e clique no seu notebook:
     - Pessoa 1: `notebooks/02_analise_P1.ipynb`
     - Pessoa 2: `notebooks/03_analise_P2_erros.ipynb`
  4. Menu **Arquivo** > **Salvar uma cópia no Drive**. A partir de agora, abra sempre essa
     cópia, porque ela guarda o seu nome e e-mail na célula 1.
- **Como saber se deu certo:** o notebook abre com o título "Análise P1: ..." (Pessoa 1) ou
  "Análise P2: ..." (Pessoa 2) e uma tabela explicando o que cada seção gera.
- **Se der errado:**
  - O notebook não aparece na lista: ele ainda não foi enviado ao GitHub. Avise o grupo, ou
    use a alternativa em "O notebook não aparece no Colab" (seção 8).
  - O repositório não aparece: confira o Passo P.1 e a opção "Incluir repositórios
    particulares".

**Não precisa de GPU.** Deixe o tipo de ambiente de execução como está (CPU).

---

## 5A. Pessoa 1 (notebook da P1: H1 e H2)

Seu foco: gerar e interpretar os resultados da **P1** (como as técnicas de transfer learning
se comportam em cada domínio e com cada quantidade de dados), das hipóteses **H1** e **H2** e
da comparação com o MedMNIST. Você também fecha o `REPRODUCIBILITY.md`.

### Até ter 24/11

#### Passo 1.1. Preencher a célula 1 e rodar o notebook (tarefa de rodar)

- **O que fazer:** rodar o notebook inteiro e enviar as suas tabelas e figuras.
- **Onde:** a sua cópia de `notebooks/02_analise_P1.ipynb` (Passo P.4).
- **Como:** na célula 1, troque:
  ```python
  GIT_NAME = "Seu Nome"
  GIT_EMAIL = "seu-email@exemplo.com"
  ```
  pelo seu nome e pelo e-mail da sua conta do GitHub. Deixe `ENVIAR = True` e não mexa em
  `REPO_URL` nem em `BRANCH`. Depois, menu **Ambiente de execução** > **Executar tudo**.
  Quando o Colab perguntar se pode dar acesso ao secret, clique em **Conceder acesso**.
- **Como saber se deu certo:**
  - Célula 2: `Pronto. Repositório em /content/DL_final_project` e `Último commit: ...`.
  - Célula 3: `Completude: 282/282 execuções do plano concluídas.` e `Análises concluídas.`
  - Seção 4: `Melhor técnica por cenário: {'Flowers k5': 'E2+E4', 'Flowers k10': 'E2+E4', 'Blood frac10': 'FT', 'Blood frac100': 'E2+E3'}`.
  - Seção 6: `LP-FT teve desvio menor que o FT em 1 de 4 cenários.`
  - Última célula: `20 arquivos copiados para o repositório.` e, por fim, `Enviado: ...`.
- **Se der errado:** cada seção do notebook tem um item "Se der errado". Se não resolver, veja
  a seção 8 deste guia. Se ainda assim não resolver, copie a mensagem de erro e mande no grupo.
  **Não edite** os arquivos de `analysis/` nem de `src/`.

#### Passo 1.2. Conferir os arquivos no GitHub (tarefa de conferir)

- **O que fazer:** confirmar que os seus arquivos chegaram ao repositório.
- **Onde:** no site do repositório, pastas `results/tables/`, `results/` e `figures/`.
- **Como:** abra cada pasta e procure os arquivos da lista abaixo.
- **Como saber se deu certo:** existem:
  - `results/tables/numeros_P1.md`, que abre formatado no GitHub, com títulos e listas;
  - `results/tables/tabela_principal_f1.csv` e `.tex`, `summary_stats.csv` e `.tex`,
    `wilcoxon.csv` e `.tex`, `h2_std.csv`, `h1_lp_vs_ft.csv`, `ancora_medmnist.csv` e
    `custo_treino.csv`;
  - `results/summary.csv` e `results/completeness.csv`;
  - `figures/fig1_f1_vs_data`, `fig2_f1_vs_params` e `fig3_seed_std`, cada uma em `.pdf` e
    `.png`;
  - `experiments/plan.csv` atualizado, com `done` na coluna `status`.
- **Se der errado:** falta algum arquivo? Rode o notebook de novo (Passo 1.1). Ele só envia o
  que mudou.

#### Passo 1.3. Avisar o grupo (tarefa de conferir)

- **O que fazer:** avisar que as análises da P1 estão prontas.
- **Onde:** no grupo.
- **Como:** mande o link de `results/tables/numeros_P1.md` no GitHub, com uma frase dizendo
  que a Tabela 1 e as Figuras 1 a 3 estão prontas.
- **Como saber se deu certo:** a Pessoa 3 confirma que consegue abrir o link.

### Até qua 25/11

#### Passo 1.4. Escrever o rascunho dos resultados da P1 (tarefa de escrever)

- **O que fazer:** escrever, no documento do artigo, a subseção **"Resultados: P1"**: de 3 a 5
  parágrafos, mais as legendas da Tabela 1 e das Figuras 1 a 3.
- **Onde:** no documento do artigo, na seção marcada `[Pessoa 1]`.
- **Com o quê:** `numeros_P1.md` e as seções 4 a 9 do notebook. Cada seção do notebook explica
  o que olhar.
- **Como:** siga este roteiro, um parágrafo por item:
  1. **Panorama** (Tabela 1, Figura 1): quais técnicas vencem em cada dataset. O transfer
     learning ajuda muito no Flowers (do zero ≈ 0,25 contra FT ≈ 0,78 no k5), mas pouco no
     BloodMNIST com 100% dos dados (0,988 contra 0,992).
  2. **H1** (seção 5 do notebook): a distância entre LP e FT em pontos e em porcentagem, nos
     dois datasets, com o Wilcoxon. Diga com clareza o que confirma e o que não confirma a H1
     (veja a seção 2 deste guia).
  3. **H2** (seção 6, Figura 3): LP-FT contra FT na média e no desvio entre seeds. Diga que a
     H2 não se confirma e em quais cenários a diferença é maior.
  4. **Parâmetros treináveis** (Figura 2): no Flowers, E2+E4 e E3+E4 superam o FT treinando
     menos parâmetros. Esse parágrafo liga a P1 à P2.
  5. **Âncora externa** (seção 8): compare com o MedMNIST v2 (Yang et al., 2023, Tabela 3;
     os valores já foram conferidos). Explique por que a comparação é só indicativa: lá, as
     imagens são 28 x 28 ampliadas para 224, o otimizador e o número de épocas são outros, e o
     artigo não diz se usa ImageNet; aqui, as imagens são 224 x 224 nativas e partimos do
     ImageNet.
- **Regras de escrita:**
  - use sempre o **F1 macro**, com 3 casas decimais;
  - para significância, cite o **p de Holm** (`p_holm`), não o p bruto;
  - "não significativo" não é o mesmo que "igual": com 8 a 10 pares, o teste tem pouco poder
    (o notebook mostra o menor p possível);
  - legenda de figura: diga o que é cada eixo, o que são as barras de erro (desvio padrão
    entre seeds) e qual é a mensagem principal.
- **Como saber se deu certo:** cada número do texto aparece em `numeros_P1.md` ou numa tabela
  de `results/tables/`.
- **Se der errado:** se um número do notebook parecer estranho, não corrija à mão: avise o
  grupo.

### Até qui 26/11

#### Passo 1.5. Fechar o `REPRODUCIBILITY.md` (tarefa de escrever)

- **O que fazer:** marcar os itens já cumpridos e completar as informações que faltam.
- **Onde:** `REPRODUCIBILITY.md`, editado no GitHub (lápis > **Commit changes**).
- **Como:**
  1. Troque `- [ ]` por `- [x]` em "Configs versionadas", "Resultados brutos em `results/`" e
     "`python -m tlsel.cli.status` mostra as 282 execuções concluídas". Na linha de progresso,
     escreva `Progresso em 24/11: 282/282.`
  2. Na tabela de hardware, preencha a linha de cada pessoa que treinou (onde rodou, GPU,
     sistema e PyTorch). Pergunte no grupo. Para quem saiu do grupo, escreva
     `Colab (GPU; campo device = cuda nos JSON)`.
  3. Sobre o `pip freeze`: quem treinou pelo Colab e ainda puder abrir o `colab_runner.ipynb`
     roda numa célula nova, depois das células 1 a 6:
     ```
     !pip freeze > experiments/pip_freeze_B.txt
     ```
     (troque `B` pela letra antiga dessa pessoa) e depois a célula 10. Se não der, escreva ao
     lado do item: `Só há experiments/pip_freeze_A.txt; as versões do torch e do torchvision
     estão em cada JSON.`
  4. **Não** marque os três itens de "O que não é determinístico". A Pessoa 3 os marca quando
     o artigo tiver o parágrafo correspondente (Passo 3.7).
- **Como saber se deu certo:** só ficam desmarcados os itens de "Ambiente" que não puderam ser
  cumpridos (com a explicação ao lado) e os três de "O que não é determinístico".
- **Se der errado:** se a tabela aparecer quebrada no GitHub, confira se cada linha começa e
  termina com `|` e tem 5 colunas.

### Até sex 27/11

#### Passo 1.6. Revisar a Discussão e a Conclusão (tarefa de conferir)

- **O que fazer:** ler a Discussão e a Conclusão escritas pela Pessoa 3 e pela Pessoa 2.
- **Onde:** no documento do artigo.
- **Como:** confira se as afirmações sobre H1 e H2 batem com o que você escreveu e com
  `numeros_P1.md`. Deixe comentários no documento em vez de reescrever o texto dos outros.
- **Como saber se deu certo:** nenhum número ou conclusão contradiz os seus resultados.
- **Se der errado:** se discordar de uma interpretação, converse no grupo antes de 28/11.

---

## 5B. Pessoa 2 (notebook da P2: H3 e análise de erros)

Seu foco: gerar e interpretar os resultados da **P2** (a seleção automática de blocos), da
hipótese **H3** e da **análise de erros**, e escrever a parte da Discussão que explica por que
a seleção falhou.

### Até ter 24/11

#### Passo 2.1. Preencher a célula 1 e rodar o notebook (tarefa de rodar)

- **O que fazer:** rodar o notebook inteiro e enviar as suas tabelas e figuras.
- **Onde:** a sua cópia de `notebooks/03_analise_P2_erros.ipynb` (Passo P.4).
- **Como:** na célula 1, troque `GIT_NAME` e `GIT_EMAIL` pelo seu nome e pelo e-mail da sua
  conta do GitHub. Deixe `ENVIAR = True`. Depois, menu **Ambiente de execução** >
  **Executar tudo** e clique em **Conceder acesso** quando o Colab pedir.
- **Como saber se deu certo:**
  - Célula 2: `Pronto. Repositório em /content/DL_final_project`.
  - Célula 3: `Completude: 282/282 execuções do plano concluídas.` e `Análises concluídas.`
  - Seção 4: na tabela "Quantas vezes cada estágio foi escolhido", `layer1` e `layer2` com
    todas as escolhas e `layer3` e `layer4` com 0.
  - Seção 7: `Escore estritamente decrescente (E1 > E2 > E3 > E4) em 30 de 36 medições.`
  - Última célula: `24 arquivos copiados para o repositório.` e `Enviado: ...`.
- **Se der errado:** cada seção do notebook tem um item "Se der errado". Veja também a seção 8
  deste guia. Se não resolver, copie a mensagem de erro e mande no grupo.

#### Passo 2.2. Conferir os arquivos no GitHub (tarefa de conferir)

- **O que fazer:** confirmar que os seus arquivos chegaram ao repositório.
- **Onde:** no site do repositório, pastas `results/tables/` e `figures/`.
- **Como saber se deu certo:** existem:
  - `results/tables/numeros_P2.md`, que abre formatado no GitHub;
  - `results/tables/p2_summary.csv` e `.tex`, `p2_per_seed.csv`, `p2_stage_frequency.csv`,
    `p2_diagnostico_escores.csv`, `p2_correlacao_escore_f1.csv` e `p2_posthoc_criterios.csv`;
  - `results/tables/errors_per_class_f1.csv`, `errors_top_confusions.csv`,
    `errors_top_confusions_nomes.csv` e `errors_flowers_piores_classes.csv`;
  - `figures/fig4_selection_scores`, `fig5_stage_combinations` e as quatro
    `errors_cm_<dataset>_<cenario>`, cada uma em `.pdf` e `.png`.
- **Se der errado:** falta algum arquivo? Rode o notebook de novo (Passo 2.1).

#### Passo 2.3. Avisar o grupo (tarefa de conferir)

- **O que fazer:** avisar que as análises da P2 estão prontas.
- **Como:** mande no grupo o link de `results/tables/numeros_P2.md` no GitHub.
- **Como saber se deu certo:** a Pessoa 3 confirma que consegue abrir o link.

### Até qua 25/11

#### Passo 2.4. Escrever o rascunho dos resultados da P2 e da análise de erros (tarefa de escrever)

- **O que fazer:** escrever, no documento do artigo, as subseções **"Resultados: P2"** e
  **"Análise de erros"**, mais as legendas da Tabela 2, das Figuras 4 e 5 e de uma ou duas
  matrizes de confusão. Escolha as mais informativas, por exemplo
  `errors_cm_bloodmnist_frac10` e `errors_cm_flowers102_k5`.
- **Onde:** no documento do artigo, nas seções marcadas `[Pessoa 2]`.
- **Com o quê:** `numeros_P2.md` e as seções 4 a 8 do notebook.
- **Como (P2):**
  1. A seleção escolheu E1+E2 em todas as medições, com e sem aquecimento. As duas variantes
     deram o mesmo resultado.
  2. Taxa de acerto, posição média e regret por cenário (Tabela 2). No Flowers, a escolha é a
     pior das 6. No Blood, o regret é pequeno (0,002 a 0,003), porque as combinações quase
     empatam.
  3. A seleção contra E3+E4, E1+E2, a escolha aleatória e a melhor combinação, com o Wilcoxon
     (seção 5 do notebook).
  4. Conclusão: a H3 não se confirma.
- **Como (análise de erros):**
  1. **BloodMNIST:** os erros se concentram entre granulócito imaturo, neutrófilo e monócito,
     que são células parecidas. Mostre o F1 por classe.
  2. **Flowers:** os pares mais confundidos são flores de cor e forma parecidas; o mais comum
     é *wallflower* confundida com *watercress*. Os nomes das classes vêm da lista do
     TensorFlow Datasets (nota na seção 8 do notebook) e ficam em inglês.
  3. **LP contra FT:** em quais classes o FT ganha mais?
- **Como saber se deu certo:** cada número do texto aparece em `numeros_P2.md` ou numa tabela
  de `results/tables/`.
- **Se der errado:** se algo no notebook não fizer sentido, avise o grupo antes de escrever.

### Até qui 26/11

#### Passo 2.5. Escrever o rascunho da Discussão sobre a H3 (tarefa de escrever)

- **O que fazer:** escrever de 2 a 3 parágrafos da **Discussão**, explicando *por que* a
  seleção falhou.
- **Onde:** no documento do artigo, na parte da Discussão marcada `[Pessoa 2]`.
- **Com o quê:** a seção 7 do notebook ("Diagnóstico") e o bloco "Diagnóstico" de
  `numeros_P2.md`.
- **Como:**
  1. **Viés de profundidade:** o escore cai do E1 ao E4 em 30 de 36 medições, e o E1 tem em
     média cerca de 2 vezes o escore do E4. A norma relativa favorece os estágios iniciais,
     qualquer que seja a tarefa.
  2. **Correlação com o F1:** no Flowers, a correlação de Spearman é de cerca de −0,85, ou
     seja, o critério aponta para o lado oposto. No Blood, ela é fraca e positiva.
  3. **Aquecimento:** não mudou nada, porque as duas variantes escolheram a mesma combinação.
  4. **Critérios alternativos (pós-hoc):** o ranking invertido teria escolhido E3+E4 e ficado
     perto da melhor combinação no Flowers. **Isso foi observado depois de ver os
     resultados**, então escreva como *sugestão de trabalho futuro*, nunca como resultado do
     método.
- **Como saber se deu certo:** o texto distingue claramente o que foi planejado (o método) do
  que é pós-hoc.
- **Se der errado:** em caso de dúvida sobre como apresentar o resultado negativo, converse
  com a Pessoa 3.

### Até sex 27/11

#### Passo 2.6. Revisar o Método e os Resultados da P1 (tarefa de conferir)

- **O que fazer:** ler o Método (Pessoa 3) e os Resultados da P1 (Pessoa 1).
- **Onde:** no documento do artigo.
- **Como:** confira se a descrição da seleção automática no Método está certa (escore,
  número de batches, aquecimento) e se os Resultados da P1 citam números que batem com
  `numeros_P1.md`. Deixe comentários no documento.
- **Como saber se deu certo:** nenhuma descrição contradiz o que o notebook mostra.

---

## 5C. Pessoa 3 (artigo)

Seu foco: **o artigo inteiro**. Você escreve as seções de enquadramento e de método, monta
tudo e faz a versão final. Você não precisa rodar nada: tudo de que precisa está no
repositório ou chega pelas Pessoas 1 e 2. Você também não precisa esperar ninguém para
começar.

### Até ter 24/11

#### Passo 3.1. Criar o documento do artigo (tarefa de escrever)

- **O que fazer:** criar o documento do artigo, já com as seções e os responsáveis.
- **Onde:** Overleaf (recomendado, porque as tabelas `.tex` e as figuras `.pdf` entram
  direto) ou Google Docs, no formato pedido pela disciplina.
- **Como:** crie as seções da tabela abaixo, cada uma com o nome do responsável entre
  colchetes, por exemplo `[Pessoa 1]`. Compartilhe com o grupo com permissão de edição.

  | Seção | Rascunho | Revisão |
  |---|---|---|
  | Resumo | Pessoa 3 | Todas |
  | 1. Introdução | Pessoa 3 | Pessoa 1 |
  | 2. Trabalhos relacionados | Pessoa 3 | Pessoa 2 |
  | 3. Dados | Pessoa 3 | Pessoa 1 |
  | 4. Método (técnicas, seleção, protocolo, métricas) | Pessoa 3 | Pessoa 2 |
  | 5.1 Resultados: P1 (H1, H2, âncora MedMNIST) | **Pessoa 1** | Pessoa 3 |
  | 5.2 Resultados: P2 (H3) | **Pessoa 2** | Pessoa 3 |
  | 5.3 Análise de erros | **Pessoa 2** | Pessoa 3 |
  | 6. Discussão (H3: Pessoa 2; limitações: Pessoa 3) | Pessoas 2 e 3 | Pessoa 1 |
  | 7. Conclusão | Pessoa 3 | Todas |
  | Reprodutibilidade e link do repositório | Pessoa 3 | Pessoa 1 |

- **Como saber se deu certo:** as Pessoas 1 e 2 confirmam que conseguem abrir e editar.
- **Se der errado:** no Overleaf gratuito, o número de colaboradores por projeto é limitado.
  Se não couber todo mundo, use o link de compartilhamento com edição.

#### Passo 3.2. Escrever a Introdução (tarefa de escrever)

- **O que fazer:** escrever a Introdução (de 3 a 5 parágrafos).
- **Onde:** no documento do artigo.
- **Com o quê:** `README.md` (seções "Visão geral", "Perguntas de pesquisa" e "Hipóteses") e
  a seção "Questão e objetivo" da proposta do M2.
- **Como:**
  1. Contexto: o transfer learning é padrão, mas *quais camadas ajustar* depende do domínio e
     da quantidade de dados.
  2. As perguntas P1 e P2.
  3. As hipóteses H1 a H3.
  4. As contribuições. Escreva-as de forma neutra por enquanto e ajuste em 27/11, quando os
     resultados estiverem fechados. Por exemplo: "um estudo controlado em dois domínios" e
     "uma análise de por que um critério baseado em gradiente falha".
- **Como saber se deu certo:** quem ler só a Introdução sabe o que foi perguntado e por quê.

### Até qua 25/11

#### Passo 3.3. Escrever os Trabalhos relacionados (tarefa de escrever)

- **O que fazer:** juntar os parágrafos escritos para o M3 num texto único.
- **Onde:** no documento do artigo.
- **Com o quê:** os parágrafos do M3 sobre He et al. (2016), Yosinski et al. (2014),
  Kornblith et al. (2019), Raghu et al. (2019), Kumar et al. (2022), Lee et al. (2023),
  Yang et al. (2023), Acevedo et al. (2020) e Nilsback e Zisserman (2008).
- **Como:** organize **por tema**, não por artigo. Por exemplo: (a) transferência e
  similaridade de domínio; (b) LP, FT e LP-FT; (c) ajuste parcial e escolha de camadas;
  (d) datasets usados. Termine dizendo o que este trabalho acrescenta.
- **Como saber se deu certo:** todas as referências aparecem na bibliografia e cada parágrafo
  tem um tema claro.

#### Passo 3.4. Escrever a seção de Dados (tarefa de escrever)

- **O que fazer:** descrever os datasets e os cenários.
- **Onde:** no documento do artigo.
- **Com o quê:** a seção "Dados" da proposta do M2, o `README.md` (seção "Cenários") e o
  `configs/default.yaml` (blocos `datasets`, `normalization` e `transforms`).
- **Como:** cubra estes pontos:
  - Flowers102: 102 classes, domínio próximo ao ImageNet; divisão oficial com 1.020 imagens de
    treino, 1.020 de validação e 6.149 de teste.
  - BloodMNIST: 8 classes de células sanguíneas, domínio distante, imagens 224 x 224; divisão
    oficial com 11.959, 1.712 e 3.421.
  - Cenários: `k5` e `k10` no Flowers; `frac10` e `frac100` no Blood.
  - Amostragem por seed (treino e validação do Flowers juntados e repartidos 10 + 10 por
    classe; `frac10` estratificado; teste sempre o oficial).
  - Pré-processamento: normalização do ImageNet, recorte aleatório e espelhamento no treino;
    Resize(256) e CenterCrop(224) na validação e no teste.
- **Como saber se deu certo:** os números batem com o `README.md` e com o `configs/default.yaml`.

#### Passo 3.5. Escrever o Método (tarefa de escrever)

- **O que fazer:** descrever o modelo, as técnicas, a seleção automática, o protocolo e as
  métricas.
- **Onde:** no documento do artigo.
- **Com o quê:** `README.md` (tabela "Técnicas"), `configs/default.yaml`, `DECISOES.md` e
  `src/tlsel/selection.py` (função `stage_gradient_scores`).
- **Como:** cubra estes pontos:
  - **Modelo:** ResNet-18 pré-treinada no ImageNet.
  - **Técnicas:** do zero, LP, FT, LP-FT e as 6 combinações de 2 estágios (tabela "Técnicas"
    do `README.md`).
  - **Seleção automática:** para cada estágio, a média, em 10 batches, de
    ‖gradiente do estágio‖₂ / ‖pesos do estágio‖₂; escolhe os 2 estágios de maior escore. A
    variante principal mede depois de 3 épocas de aquecimento só da cabeça; a ablação mede com
    a cabeça aleatória.
  - **Protocolo:** SGD com momentum 0,9, cosine, batch 64, early stopping pelo F1 macro na
    validação (paciência 8), máximo de épocas por cenário, busca de LR com 3 valores na seed 0
    e no cenário menor, 5 seeds (3 no `frac100`).
  - **Decisões importantes** (do `DECISOES.md`): as BatchNorm das partes congeladas ficam em
    `eval()`; no LP-FT, as épocas da fase 1 são adicionais; normalização do ImageNet em todas
    as técnicas.
  - **Métricas e estatística:** F1 macro (principal) e acurácia; média, desvio e IC 95%;
    Wilcoxon pareado por (cenário, seed), agrupando os cenários de cada dataset, com correção
    de Holm.
- **Como saber se deu certo:** alguém de fora conseguiria refazer o experimento só lendo o
  Método.

### Até qui 26/11

#### Passo 3.6. Inserir as tabelas e as figuras e revisar os rascunhos (tarefa de escrever e de conferir)

- **O que fazer:** colocar as tabelas e as figuras no documento e revisar os rascunhos das
  Pessoas 1 e 2.
- **Onde:** no documento do artigo, com os arquivos baixados do GitHub.
- **Como:** baixe do GitHub (abra o arquivo > botão de download) e insira:

  | No artigo | Arquivo |
  |---|---|
  | Tabela 1 | `results/tables/tabela_principal_f1.tex` |
  | Tabela 2 | `results/tables/p2_summary.tex` |
  | Tabela do Wilcoxon (opcional ou apêndice) | `results/tables/wilcoxon.tex` |
  | Tabela completa (apêndice) | `results/tables/summary_stats.tex` |
  | Figura 1 | `figures/fig1_f1_vs_data.pdf` |
  | Figura 2 | `figures/fig2_f1_vs_params.pdf` |
  | Figura 3 | `figures/fig3_seed_std.pdf` |
  | Figura 4 | `figures/fig4_selection_scores.pdf` |
  | Figura 5 | `figures/fig5_stage_combinations.pdf` |
  | Análise de erros | `figures/errors_cm_bloodmnist_frac10.pdf` (e outra escolhida pela Pessoa 2) |

  No Overleaf: **Upload** dos `.pdf` e cópia do conteúdo dos `.tex` (ou `\input{}`). As
  tabelas usam `booktabs`: inclua `\usepackage{booktabs}` no preâmbulo. No Google Docs, use
  os `.png` e monte as tabelas a partir dos `.csv`.

  Depois, revise os rascunhos das Pessoas 1 e 2: confira se cada número bate com
  `numeros_P1.md` e `numeros_P2.md`.
- **Como saber se deu certo:** todas as tabelas e figuras aparecem no documento, com legenda,
  e são citadas no texto.
- **Se der errado:** se uma tabela ou figura ainda não estiver no GitHub, escreva em volta
  dela com um marcador (por exemplo, `[TABELA 1]`), siga em frente e cobre a pessoa
  responsável.

### Até sex 27/11

#### Passo 3.7. Escrever Resumo, Discussão, limitações e Conclusão (tarefa de escrever)

- **O que fazer:** fechar as seções que dependem dos resultados e ter a **versão completa
  até a noite**.
- **Onde:** no documento do artigo.
- **Como:**
  - **Resumo** (de 150 a 250 palavras): o problema, o que foi feito, os resultados principais
    (H1 em parte, H2 não, H3 não, com o diagnóstico do viés de profundidade) e a mensagem
    final.
  - **Discussão:** junte o rascunho da Pessoa 2 (por que a H3 falhou) com uma leitura geral
    da P1.
  - **Limitações:**
    - uma só arquitetura (ResNet-18);
    - 3 a 5 seeds;
    - busca de LR só na seed 0 e no cenário menor;
    - comparação com o MedMNIST só indicativa;
    - o determinismo em GPU não é garantido, e as pessoas usaram GPUs diferentes (copie de
      `REPRODUCIBILITY.md`, seção "O que não é determinístico").
  - **Conclusão:** responda P1 e P2 diretamente, em um parágrafo cada, e diga o que fica para
    trabalho futuro (critérios de seleção sem viés de profundidade).
  - Ajuste as contribuições da Introdução (Passo 3.2) aos resultados.
  - No GitHub, marque os três itens de "O que não é determinístico" no `REPRODUCIBILITY.md`.
- **Como saber se deu certo:** o artigo pode ser lido do começo ao fim sem marcadores
  pendentes.

### Até sáb 28/11

#### Passo 3.8. Aplicar a revisão cruzada e fechar a versão final (tarefa de escrever)

- **O que fazer:** juntar os comentários das Pessoas 1 e 2 e fechar o texto.
- **Onde:** no documento do artigo.
- **Como:** resolva os comentários. Confira o limite de páginas, as referências, a numeração
  das tabelas e das figuras e se todas são citadas no texto. Confira se o artigo tem o
  **link do repositório**: `https://github.com/stefany-cn/DL_final_project`.
- **Como saber se deu certo:** não sobra nenhum comentário aberto, e o PDF gera sem erros.

### Dom 29/11 (folga)

#### Passo 3.9. Link do artigo no README e tag do protocolo (tarefa de escrever)

- **O que fazer:** deixar o repositório pronto para quem chegar pelo artigo.
- **Onde:** no GitHub.
- **Como:**
  1. Abra o `README.md`, clique no lápis e troque `ADICIONAR_LINK_DO_ARTIGO` (linha 5) pelo
     link do artigo. Clique em **Commit changes**.
  2. Na página do repositório, **Releases** > **Create a new release** > **Choose a tag** >
     escreva `v1-protocolo` > **Create new tag** > título "Versão dos resultados do artigo" >
     **Publish release**.
- **Como saber se deu certo:** o README mostra o link certo, e a página **Releases** mostra
  `v1-protocolo`.
- **Se der errado:** se não aparecer "Releases", procure **Tags** na página principal do
  repositório.

### Seg 30/11

#### Passo 3.10. Entregar (tarefa de escrever)

- **O que fazer:** entregar o artigo pelo canal da disciplina.
- **Como saber se deu certo:** a entrega aparece como enviada.
- **Depois:** avise o grupo para todos apagarem os tokens (seção 9, "Depois da entrega").

---

## 6. Rotina de cada sessão no Colab

Faça isto **toda vez** que for rodar um dos notebooks (Pessoas 1 e 2).

1. **Abrir:** abra a **sua cópia** do notebook no Drive (Passo P.4).
2. **Conferir a célula 1:** o seu nome, o seu e-mail e `ENVIAR = True`.
3. **Rodar tudo:** **Ambiente de execução** > **Executar tudo**.
4. **Conferir:** em cada seção, compare a saída com o item "Como saber se deu certo".
5. **Conferir o envio:** a última célula termina com `Enviado: ...` ou com
   `Nada novo para enviar.` Os dois estão certos.

**Pode rodar de novo à vontade.** O notebook regenera tudo a partir de `results/` e só envia o
que mudou. Se o Colab desconectar no meio, abra de novo e rode tudo outra vez: nada se perde.

---

## 7. Rodar os notebooks no computador (opcional)

Só se o Colab não estiver disponível. É preciso ter Python 3.10 ou superior e o repositório
clonado (guia principal, Passo L.1).

1. No terminal, dentro da pasta do repositório, instale as bibliotecas das análises (não
   precisa de PyTorch):
   ```
   pip install pandas scipy scikit-learn matplotlib pyyaml jupyter
   ```
2. Traga a versão mais recente do repositório:
   ```
   git pull
   ```
3. Abra o notebook de dentro da pasta `notebooks/`:
   ```
   jupyter notebook notebooks/02_analise_P1.ipynb
   ```
   (Pessoa 2: `notebooks/03_analise_P2_erros.ipynb`.)
4. Preencha a célula 1 e rode tudo. Fora do Colab, o envio usa as credenciais do git do seu
   computador.

- **Como saber se deu certo:** as mesmas saídas do Colab. No Windows, a célula 3 pode demorar
  um pouco mais, porque copia cerca de 100 MB de resultados para uma pasta temporária.

---

## 8. Problemas comuns

### `Falha ao clonar` na célula 2

- **Por quê:** o Colab não conseguiu acessar o repositório com o seu token.
- **O que fazer:** confira o secret `GITHUB_TOKEN` (Passo P.3): o nome exato, o **Acesso ao
  notebook** ligado e o token dentro da validade. Confira também se você ainda é colaboradora
  (Passo P.1). Depois, rode a célula 2 de novo.

### `ATENÇÃO: sem GITHUB_TOKEN nos Secrets`

- **Por quê:** o notebook não achou o token.
- **O que fazer:** para só olhar os resultados, troque `ENVIAR = False` na célula 1 e rode
  tudo. Para enviar, configure o token (Passos P.2 e P.3) e rode de novo.

### `Completude` diferente de 282/282

- **Por quê:** não deveria acontecer, porque todos os resultados estão no GitHub.
- **O que fazer:** não continue. Mande a saída da célula 3 no grupo.

### `ERRO: o script acima falhou`

- **O que fazer:** copie as linhas acima do erro e mande no grupo. **Não edite** os arquivos
  de `analysis/` nem de `src/`.

### Erro no envio (última célula)

- `403`, `Permission denied` ou `Authentication failed`: o token não tem permissão de escrita.
  No token clássico, falta o escopo `repo`; ou o convite de colaboradora não foi aceito. Gere
  outro token (Passo P.2), atualize o secret (Passo P.3) e rode tudo de novo.
- `rejected`, `rebase` ou `CONFLICT`: não tente resolver sozinha. Rode a célula 2 e depois a
  última célula de novo. Se continuar, copie a mensagem e mande no grupo. Nada se perde: o
  notebook regenera tudo a cada execução.

### `ATENÇÃO: não encontrei ...` na última célula

- **Por quê:** alguma célula anterior falhou, e um arquivo não foi gerado.
- **O que fazer:** rode o notebook inteiro de novo (**Executar tudo**) e veja qual célula dá
  erro.

### O notebook não aparece no Colab

- **Por quê:** o notebook ainda não foi enviado ao GitHub, ou o Colab não tem acesso aos
  repositórios particulares.
- **O que fazer:** confira se marcou **Incluir repositórios particulares** (Passo P.4). Se
  mesmo assim não aparecer, peça o arquivo `.ipynb` a quem tem o repositório atualizado e, no
  Colab, use **Arquivo** > **Fazer upload de notebook**. O notebook funciona igual: ele mesmo
  clona o repositório na célula 2.

### Um número ou uma figura parece errado

- **O que fazer:** **não** edite a tabela ou a figura à mão. Avise o grupo dizendo o arquivo,
  a linha e o que parece errado. Se o grupo concluir que há um erro, ele é corrigido no código
  e os notebooks são rodados de novo.

---

## 9. Checklists por data

### Pessoa 1

- **ter 24/11:**
  - [ ] Notebook 02 rodado, com `Enviado: ...` na última célula
  - [ ] `numeros_P1.md`, Tabela 1 e Figuras 1 a 3 no GitHub
  - [ ] Link de `numeros_P1.md` enviado ao grupo
- **qua 25/11:**
  - [ ] Rascunho da seção 5.1 (Resultados: P1) no documento do artigo, com as legendas
- **qui 26/11:**
  - [ ] `REPRODUCIBILITY.md` atualizado
- **sex 27/11:**
  - [ ] Discussão e Conclusão revisadas, com comentários no documento

### Pessoa 2

- **ter 24/11:**
  - [ ] Notebook 03 rodado, com `Enviado: ...` na última célula
  - [ ] `numeros_P2.md`, Tabela 2, Figuras 4 e 5 e matrizes de confusão no GitHub
  - [ ] Link de `numeros_P2.md` enviado ao grupo
- **qua 25/11:**
  - [ ] Rascunhos das seções 5.2 (Resultados: P2) e 5.3 (Análise de erros), com as legendas
- **qui 26/11:**
  - [ ] Rascunho da Discussão sobre a H3, com os critérios pós-hoc só como trabalho futuro
- **sex 27/11:**
  - [ ] Método e Resultados da P1 revisados, com comentários no documento

### Pessoa 3

- **ter 24/11:**
  - [ ] Documento do artigo criado e compartilhado
  - [ ] Introdução escrita
- **qua 25/11:**
  - [ ] Trabalhos relacionados, Dados e Método escritos
- **qui 26/11:**
  - [ ] Tabelas e figuras inseridas; números conferidos com `numeros_P1.md` e `numeros_P2.md`
- **sex 27/11:**
  - [ ] Resumo, Discussão, limitações e Conclusão escritos; versão completa
  - [ ] Itens de "O que não é determinístico" marcados no `REPRODUCIBILITY.md`
- **sáb 28/11:**
  - [ ] Revisão cruzada aplicada; versão final
- **dom 29/11:**
  - [ ] Link do artigo no `README.md` e tag `v1-protocolo` criada
- **seg 30/11:**
  - [ ] Artigo entregue

### Todas, depois da entrega

- [ ] Token do GitHub apagado (**Settings** > **Developer settings** > **Personal access
      tokens** > o token `colab-dl` > **Delete**)
- [ ] Secret `GITHUB_TOKEN` apagado do Colab (ícone de chave > lixeira)

---

## 10. Glossário

Termos novos desta fase. Os termos gerais (commit, push, token, seed, F1 macro etc.) estão no
glossário do `GUIA_PASSO_A_PASSO.md`.

- **P1, P2, H1, H2, H3:** as perguntas de pesquisa e as hipóteses do projeto (veja o
  `README.md`).
- **LP, FT, LP-FT:** linear probing (treina só a última camada), fine-tuning completo (treina
  a rede toda) e LP seguido de FT.
- **Estágio (E1 a E4):** cada um dos 4 blocos residuais da ResNet-18 (`layer1` a `layer4`).
  "E2+E4" é a técnica `stages_24`, que treina os estágios 2 e 4 e a cabeça.
- **Escore da seleção:** o número que a seleção automática calcula para cada estágio:
  ‖gradiente‖ / ‖pesos‖, medido em poucos batches antes do treino.
- **Regret:** quanto de F1 se perde ao usar a combinação escolhida pela seleção em vez da
  melhor das 6. Zero é perfeito.
- **Taxa de acerto:** em quantas seeds a seleção escolheu exatamente a melhor combinação.
- **Wilcoxon:** teste estatístico que compara dois métodos par a par (mesmo cenário e mesma
  seed) sem supor uma distribuição normal.
- **Correção de Holm:** ajuste dos p-valores quando se fazem muitas comparações ao mesmo
  tempo. Cite sempre o `p_holm`.
- **Correlação de Spearman:** mede se duas listas estão na mesma ordem. +1 é a mesma ordem;
  −1 é a ordem invertida; 0 é nenhuma relação.
- **Pós-hoc:** análise escolhida depois de ver os resultados. Serve para gerar ideias, não
  para confirmar hipóteses.
- **Âncora externa:** um resultado publicado por outros autores, usado para conferir se os
  nossos números estão numa faixa razoável.
- **booktabs:** pacote do LaTeX usado nas tabelas `.tex` geradas.

---

## 11. Pendências do repositório

Itens que ainda dependem de alguém do grupo:

1. **Versões das bibliotecas das Pessoas B, C e D (antigas).** Só existe o
   `experiments/pip_freeze_A.txt`. O Passo 1.5 explica como registrar a falta.
2. **Hardware de quem treinou.** A tabela do `REPRODUCIBILITY.md` só tem a linha da Pessoa A
   (Passo 1.5).
3. **Tag `v1-protocolo`.** Ainda não existe (Passo 3.9).
4. **Link do artigo no `README.md`.** Ainda é `ADICIONAR_LINK_DO_ARTIGO` (Passo 3.9).
5. **Seção 11 do `GUIA_PASSO_A_PASSO.md`.** Os itens 1 a 4 de lá (datasets reais, GPU,
   envio automático e notebooks no Colab) já foram resolvidos na prática. Pode ser atualizada
   depois da entrega.
