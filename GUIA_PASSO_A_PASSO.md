# Guia passo a passo do grupo

Este guia diz a cada pessoa (A, B, C e D) **o que fazer, em que ordem, em quais arquivos mexer
e como saber se deu certo**. Você não precisa entender o repositório inteiro. Leia as seções 1
a 4, depois só a **sua** seção (5A, 5B, 5C ou 5D) e use as seções 6 a 9 quando precisar.

Sumário:

1. [Leia isto primeiro](#1-leia-isto-primeiro)
2. [Arquivos que ninguém deve alterar sozinho](#2-arquivos-que-ninguém-deve-alterar-sozinho)
3. [Preparação (todos, uma vez só)](#3-preparação-todos-uma-vez-só)
4. [Fase 0 (todos juntos, até 29/10)](#4-fase-0-todos-juntos-até-2910)
5. Seções de cada pessoa: [Pessoa A](#5a-pessoa-a-dados-e-baselines-simples), [Pessoa B](#5b-pessoa-b-fine-tuning-e-âncora-externa), [Pessoa C](#5c-pessoa-c-seleção-automática), [Pessoa D](#5d-pessoa-d-protocolo-e-estatística)
6. [Rotina de cada sessão no Colab](#6-rotina-de-cada-sessão-no-colab)
7. [Problemas comuns](#7-problemas-comuns)
8. [Checklists por marco](#8-checklists-por-marco)
9. [Glossário](#9-glossário)
10. [Pendências do repositório](#10-pendências-do-repositório)

### Calendário

| Data | O que acontece |
|---|---|
| até 29/10 | Fase 0 (todos juntos) |
| 01/11 | Cada pessoa entrega sua seção do M2 |
| 02/11 | Pessoa C envia a proposta consolidada; revisão rápida de todos |
| 03/11 | **Entrega do M2** (proposta de 1 a 2 páginas) |
| 04/11 de manhã | Cada pessoa envia seus parágrafos de trabalhos relacionados para a Pessoa B |
| 05/11 | **Entrega do M3** (trabalhos relacionados, pipeline executável, baseline inicial, plano de experimentos) |
| 11/11 | Checkpoint de progresso dos treinos |
| 15/11 | Todos os treinos concluídos e enviados ao repositório |
| 16 e 17/11 | Tabelas, gráficos e análises |
| 18/11 | Revisão final |
| 19/11 | **Entrega do M4** (tabelas e gráficos preliminares, análise de erros, decisões metodológicas, checklist de reprodutibilidade) |

---

## 1. Leia isto primeiro

Quase todo o código já está pronto e testado. O trabalho de cada pessoa é **rodar os próprios
experimentos no Google Colab**, **conferir se os resultados fazem sentido** e **escrever as
partes de texto** da proposta e do artigo. Cada tarefa deste guia vem marcada como
"tarefa de rodar", "tarefa de conferir" ou "tarefa de escrever".

Pastas e arquivos que alguém vai usar:

- `notebooks/colab_runner.ipynb`: o notebook que todos usam para rodar os experimentos.
- `notebooks/00_data_check.ipynb`: verificação dos dados (só a Pessoa A).
- `configs/default.yaml`: todos os valores do experimento (épocas, batch size etc.). Só se muda na Fase 0.
- `configs/lr/`: o learning rate escolhido para cada técnica. É preenchido sozinho pela busca de learning rate.
- `results/`: os resultados de cada execução, um arquivo por execução. É preenchido sozinho.
- `figures/`: os gráficos do artigo (gerados pela Pessoa D no M4).
- `DECISOES.md` e `REPRODUCIBILITY.md`: registro de decisões e checklist de reprodutibilidade.

Todo o resto (`src/`, `tests/`, `analysis/`, `experiments/`, `Makefile`, `pyproject.toml` etc.)
pode ser ignorado. Os comandos deste guia já usam esses arquivos por você.

**Onde rodar os comandos.** Quase tudo roda em uma **célula do Colab**: no notebook, clique em
"+ Código" para criar uma célula, cole o comando e aperte Shift+Enter. Nas células do Colab,
os comandos começam com `!`. Se você tiver o repositório instalado no seu computador (veja o
README), pode rodar os mesmos comandos no **terminal do computador**, sem o `!`.

---

## 2. Arquivos que ninguém deve alterar sozinho

Estes arquivos definem como **todos** os experimentos são feitos. Se um deles mudar depois que
os treinos começaram, os resultados antigos e os novos deixam de ser comparáveis.

| Arquivo | O que define |
|---|---|
| `src/tlsel/data.py` | Como os dados são amostrados e transformados |
| `src/tlsel/models.py` | O modelo e o congelamento das camadas |
| `src/tlsel/techniques.py` | Quais camadas cada técnica treina |
| `src/tlsel/train.py` | O loop de treino, o early stopping e as métricas |
| `src/tlsel/selection.py` | A seleção automática de blocos |
| `src/tlsel/runner.py` e `src/tlsel/results.py` | Como cada execução roda e como o resultado é gravado |
| `configs/default.yaml` | Todos os hiperparâmetros |
| `configs/owners.yaml` | Quem roda cada técnica |

Regras:

1. **Antes** de qualquer mudança nesses arquivos, avise o grupo e espere a concordância.
2. Registre a mudança no `DECISOES.md` (data, decisão, motivo, responsável). O formato está no Passo 0.4 da seção 4.
3. **Nunca** apague nem edite à mão arquivos dentro de `results/` ou `configs/lr/`. Eles são gerados pelos comandos.
4. Não use a opção `--force` (que refaz execuções já concluídas) sem combinar com o grupo.

---

## 3. Preparação (todos, uma vez só)

> **Atenção sobre o token do GitHub.** O token "fine-grained" (com permissão só em um
> repositório) só funciona para repositórios cujo dono é **você** ou uma **organização** do
> GitHub da qual você faz parte. Ele não funciona em um repositório pessoal de outra pessoa.
> Por isso, o recomendado é criar o repositório dentro de uma **organização gratuita** do
> grupo (Passo P.0).

### Passo P.0. Publicar o repositório no GitHub (só uma pessoa do grupo; combinem quem)

- **O que fazer:** criar uma organização do grupo no GitHub, criar o repositório nela, enviar o código e convidar os outros três.
- **Onde:** no site do GitHub e no **terminal do computador** de quem tem a pasta do projeto.
- **Como:**
  1. No GitHub, clique no "+" (canto superior direito) > **New organization** > plano **Free**. Dê um nome (por exemplo, `dl-ufrgs-grupoX`).
  2. Na organização, clique em **Repositories** > **New repository**. Nome sugerido: `DL_final_project`. Marque **Private**. **Não** marque "Add a README" (o repositório precisa nascer vazio).
  3. No seu computador, abra `notebooks/colab_runner.ipynb` (por exemplo, no VS Code) e, na célula 1, troque `https://github.com/USUARIO/REPOSITORIO.git` pelo endereço real, por exemplo `https://github.com/dl-ufrgs-grupoX/DL_final_project.git`. Salve.
  4. No terminal do computador, dentro da pasta do projeto, rode (trocando o endereço):
     ```bash
     git init
     git add .
     git commit -m "esqueleto inicial do repositório"
     git branch -M main
     git remote add origin https://github.com/dl-ufrgs-grupoX/DL_final_project.git
     git push -u origin main
     ```
  5. Na organização, vá em **People** > **Invite member** e convide os outros três (pelo usuário ou e-mail do GitHub). Depois, no repositório, vá em **Settings** > **Collaborators and teams** > **Add people** e dê o papel **Write** a cada um.
- **Como saber se deu certo:** a página do repositório no GitHub mostra as pastas `configs`, `notebooks`, `src` etc. e o arquivo `README.md`.
- **Se der errado:**
  - `git: command not found` ou `'git' não é reconhecido`: instale o Git (https://git-scm.com) e abra um terminal novo.
  - O push pede usuário e senha: o GitHub não aceita a senha da conta. Use o login pelo navegador que aparece, ou um token como senha.
  - `Updates were rejected`: o repositório não nasceu vazio. Apague-o e crie de novo sem README.

### Passo P.1. Ter uma conta no GitHub e aceitar o convite

- **O que fazer:** entrar no GitHub e aceitar o convite da organização e do repositório.
- **Onde:** https://github.com e o seu e-mail.
- **Como:** se não tiver conta, clique em **Sign up** e crie uma. Depois abra o e-mail de convite (ou https://github.com/notifications) e clique em **Accept invitation**. Faça isso para a organização e para o repositório.
- **Como saber se deu certo:** você consegue abrir a página do repositório e vê o botão **Code** (verde).
- **Se der errado:** se o convite expirou ou não chegou, peça para a pessoa do Passo P.0 enviar de novo e confira se ela usou o seu usuário correto.

### Passo P.2. Criar o token do GitHub

O token é uma "senha" que permite ao Colab enviar resultados para o repositório.

- **O que fazer:** criar um token fine-grained com permissão de escrita só neste repositório.
- **Onde:** no site do GitHub.
- **Como:**
  1. Clique na sua foto (canto superior direito) > **Settings**.
  2. No menu da esquerda, lá embaixo: **Developer settings** > **Personal access tokens** > **Fine-grained tokens** > **Generate new token**.
  3. **Token name:** `colab-dl`. **Expiration:** escolha uma data depois de 30/11.
  4. **Resource owner:** escolha a **organização** do grupo (não o seu usuário).
  5. **Repository access:** **Only select repositories** e selecione só o repositório do grupo.
  6. **Permissions** > **Repository permissions** > **Contents**: **Read and write**. Não mexa em mais nada.
  7. Clique em **Generate token** e **copie o token** (começa com `github_pat_`). Ele só aparece uma vez.
- **Como saber se deu certo:** o token aparece na lista de Fine-grained tokens. Se a organização exigir aprovação, ele aparece como pendente até um dono da organização aprovar.
- **Se der errado:**
  - A organização não aparece em "Resource owner": você ainda não aceitou o convite da organização (Passo P.1).
  - Token "pending": o dono da organização deve aprovar em **Settings da organização** > **Personal access tokens** > **Pending requests**.
  - Perdeu o token: apague-o e gere outro.

### Passo P.3. Abrir o notebook do Colab a partir do GitHub

- **O que fazer:** abrir `notebooks/colab_runner.ipynb` no Colab e salvar uma cópia no seu Drive.
- **Onde:** https://colab.research.google.com
- **Como:**
  1. No Colab, menu **Arquivo** > **Abrir notebook** > aba **GitHub**.
  2. Marque **Incluir repositórios particulares** e autorize o Colab no GitHub quando pedir.
  3. Escolha o repositório do grupo e clique em `notebooks/colab_runner.ipynb`.
  4. Menu **Arquivo** > **Salvar uma cópia no Drive**. A partir de agora, abra sempre essa cópia (ela guarda a sua letra na célula 1).
- **Como saber se deu certo:** o notebook abre com o título "Execução dos experimentos no Google Colab" e as seções numeradas de 1 a 11.
- **Se der errado:** o repositório não aparece na lista: confira se marcou "Incluir repositórios particulares" e se aceitou o convite (Passo P.1).

### Passo P.4. Guardar o token nos Secrets do Colab

- **O que fazer:** guardar o token com o nome `GITHUB_TOKEN`, que é o nome que o notebook procura.
- **Onde:** no notebook aberto no Colab, barra lateral da esquerda, ícone de **chave** ("Secrets").
- **Como:** clique em **Adicionar novo secret**. Em **Nome**, escreva exatamente `GITHUB_TOKEN`. Em **Valor**, cole o token. Ative a chave **Acesso ao notebook**.
- **Como saber se deu certo:** o secret `GITHUB_TOKEN` aparece na lista com o acesso ativado. Na primeira vez que o notebook usar o token, o Colab pergunta se pode dar acesso: clique em **Conceder acesso**.
- **Se der errado:** nunca cole o token dentro de uma célula do notebook. Se fez isso por engano, apague o token no GitHub e gere outro.

### Passo P.5. Escolher a GPU

A GPU é a placa que deixa os treinos muito mais rápidos.

- **O que fazer:** ligar a GPU no Colab.
- **Onde:** menu **Ambiente de execução** > **Alterar o tipo de ambiente de execução**.
- **Como:** em **Acelerador de hardware**, escolha **GPU T4** e clique em **Salvar**.
- **Como saber se deu certo:** a célula 2 do notebook mostra `GPU disponível: Tesla T4`.
- **Se der errado:** a célula 2 mostra `ATENÇÃO: sem GPU`. Faça o passo de novo. Se o Colab disser que não há GPU disponível, veja "Acabou a cota de GPU" na seção 7.

### Passo P.6. Preencher a célula 1 e montar o Drive (primeira sessão)

- **O que fazer:** preencher seus dados na célula 1 e rodar as células 1 a 6 pela primeira vez.
- **Onde:** `notebooks/colab_runner.ipynb` (a sua cópia no Drive), células 1 a 6.
- **Como:** na célula 1, troque:
  ```python
  OWNER = "A"  # troque pela sua letra: A, B, C ou D
  GIT_NAME = "Seu Nome"
  GIT_EMAIL = "seu-email@exemplo.com"
  ```
  Confira se `REPO_URL` tem o endereço real do repositório (se ainda estiver `USUARIO/REPOSITORIO`, corrija). Depois rode as células 1, 2, 3, 4, 5 e 6, uma de cada vez (Shift+Enter). Na célula 3, o Colab pede permissão para acessar o Google Drive: escolha sua conta e clique em **Permitir**.
- **Como saber se deu certo:**
  - Célula 3: `DATA_ROOT = /content/drive/MyDrive/dl-projeto/data`.
  - Célula 4: termina mostrando o último commit (uma linha com um código curto e uma mensagem).
  - Célula 6: `Git configurado para push.`
- **Se der errado:**
  - Célula 4 com `Authentication failed` ou `Repository not found`: token errado, sem permissão ou ainda pendente (Passos P.2 e P.4).
  - Célula 6 com `AssertionError: Defina o segredo GITHUB_TOKEN`: o secret não existe, tem outro nome ou está sem "Acesso ao notebook" (Passo P.4).

---

## 4. Fase 0 (todos juntos, até 29/10)

Na Fase 0, o grupo confere o código, decide os valores do experimento e "congela" o protocolo.
Depois disso, ninguém muda nada sem avisar (seção 2).

### Passo 0.1. Rodar os testes automáticos (tarefa de conferir)

- **O que fazer:** confirmar que o código funciona na sua sessão do Colab.
- **Onde:** `notebooks/colab_runner.ipynb`, numa célula nova criada logo depois da célula 5 (depois de rodar as células 1 a 5).
- **Como:** cole na célula nova e rode:
  ```
  !make test
  ```
- **Como saber se deu certo:** a última linha mostra algo como `58 passed in ...s`, sem nenhum `failed`.
- **Se der errado:** se aparecer `failed` ou `error`, copie a mensagem e mande no grupo. Não comece os treinos até resolver.

### Passo 0.2. Rodar o smoke test (tarefa de conferir)

O smoke test é um teste rápido do caminho completo (dados, treino, avaliação e gravação), com
dados sintéticos e sem download.

- **O que fazer:** rodar o smoke test com dados sintéticos.
- **Onde:** `notebooks/colab_runner.ipynb`, numa célula nova depois da célula 5.
- **Como:**
  ```
  !make smoke
  ```
- **Como saber se deu certo:** a última linha mostra `Smoke concluído em ...s; 15 arquivos JSON verificados em /content/.../results_smoke.` (o número é maior se a célula 7 já tiver rodado antes, porque ela grava na mesma pasta). Os arquivos vão para `results_smoke/`, que nunca é enviado ao GitHub.
- **Se der errado:** copie a mensagem de erro e mande no grupo.

### Passo 0.3. Revisar os valores marcados "Fase 0" (tarefa de conferir, todos juntos)

- **O que fazer:** em uma reunião, ler e decidir os valores do experimento.
- **Onde:** `configs/default.yaml` (abra no GitHub para ler) e `DECISOES.md`.
- **Como:** revisem juntos estes blocos do `configs/default.yaml` (os que têm o comentário `# Fase 0`) e mais as épocas e seeds dos cenários:

  | Bloco | Valores atuais |
  |---|---|
  | `transforms` | imagem 224, Resize 256, recorte aleatório com `scale` [0,8, 1,0], espelhamento horizontal |
  | `training` | SGD, momentum 0,9, weight decay 1e-4, cosine, batch 64, paciência 8, precisão mista, 2 workers |
  | `lpft` | `lp_epochs: 10`, `lp_lr: 1.0e-2` |
  | `selection` | `warmup_epochs: 3`, `warmup_lr: 1.0e-2`, `n_batches: 10`, `augment: false` |
  | `lr_search` | `lp`: [1e-3, 1e-2, 1e-1]; demais: [1e-4, 1e-3, 1e-2] |
  | `datasets` | `max_epochs`: k5 e k10 = 50, frac10 = 30, frac100 = 15; seeds 0 a 4 (0 a 2 no frac100) |

  Decidam também as linhas "A confirmar na Fase 0" do `DECISOES.md`. Duas pedem atenção:
  - O `lpft.lp_lr` é **um único valor para os dois datasets** e **não** é buscado automaticamente (veja a seção 10). Sugestão: a Pessoa A faz a busca do `lp` primeiro, e o grupo decide o `lp_lr` com base nela **antes** de a Pessoa B fazer a busca do `lpft`.
  - No `lpft`, as épocas da fase 1 são somadas ao máximo de épocas da fase 2.

  Para mudar um valor: no GitHub, abra `configs/default.yaml`, clique no **lápis** (Edit this file), troque só o número, mantendo os espaços do começo da linha, e clique em **Commit changes**. Exemplo (mudar a paciência de 8 para 10):
  ```yaml
    early_stopping_patience: 10   # monitorando o F1 macro na validação
  ```
- **Como saber se deu certo:** depois da mudança, rode de novo os Passos 0.1 e 0.2 (rode antes a célula 4, para trazer a mudança para o Colab). Os testes devem continuar passando.
- **Se der errado:** se os testes quebrarem depois da mudança, o arquivo provavelmente ficou com a indentação errada. Desfaça a mudança no GitHub (abra o arquivo > **History** > compare) ou peça ajuda no grupo.

### Passo 0.4. Registrar as decisões no `DECISOES.md` (tarefa de escrever)

- **O que fazer:** marcar cada decisão como confirmada ou alterada.
- **Onde:** `DECISOES.md`, editado no GitHub (lápis > Commit changes).
- **Como:** em cada linha, troque `**A confirmar na Fase 0.**` por `**Confirmada.**` e atualize a data. Se mudaram algo, escreva a nova decisão. Exemplo de linha preenchida:
  ```
  | 2026-10-29 | **Confirmada.** Paciência do early stopping aumentada de 8 para 10 épocas (`training.early_stopping_patience`). | Com 5 imagens por classe, a validação oscila muito e 8 épocas pararam cedo demais no smoke real. | Grupo (reunião de 29/10) |
  ```
- **Como saber se deu certo:** no GitHub, o `DECISOES.md` mostra a tabela formatada, sem linhas quebradas.
- **Se der errado:** se a tabela aparecer quebrada, confira se a linha começa e termina com `|` e tem 4 colunas.

### Passo 0.5. Congelar o protocolo (uma pessoa, no fim da Fase 0)

- **O que fazer:** criar a tag `v1-protocolo`, que marca a versão do código usada nos experimentos.
- **Onde:** no repositório no GitHub.
- **Como:** na página do repositório, **Releases** (coluna da direita) > **Create a new release** > **Choose a tag**, escreva `v1-protocolo` > **Create new tag** > título "Protocolo congelado" > **Publish release**.
- **Como saber se deu certo:** a página **Releases** mostra `v1-protocolo`.
- **Se der errado:** se não aparecer "Releases", procure **Tags** na página principal do repositório.

---

## 5A. Pessoa A (dados e baselines simples)

Técnicas: `scratch`, `lp` e `stages_34`. Total: 54 treinos e 18 execuções da busca de learning rate.

**Onde entregar os textos:** o repositório **não** tem lugar para os textos da proposta e do
artigo. Usem um documento compartilhado do grupo (Google Docs ou Overleaf) com uma seção para
cada pessoa.

### Antes do M2 (até 01/11)

#### Passo A.1. Escrever a seção "Dados" da proposta (tarefa de escrever)

- **O que fazer:** escrever a seção Dados (1 a 3 parágrafos).
- **Onde:** no documento compartilhado do grupo, até 01/11.
- **Como:** cubra os pontos abaixo. As informações estão no `README.md` (seção Cenários) e no `configs/default.yaml` (blocos `datasets`, `normalization` e `transforms`):
  - Flowers102: 102 classes, domínio próximo ao ImageNet; divisão oficial 1.020 treino, 1.020 validação, 6.149 teste.
  - BloodMNIST: 8 classes de células sanguíneas, domínio distante, 224 x 224; divisão oficial 11.959 / 1.712 / 3.421.
  - Cenários: `k5` e `k10` no Flowers102; `frac10` e `frac100` no BloodMNIST.
  - Amostragem por seed: no Flowers102, treino e validação oficiais são juntados e repartidos por classe (10 + 10) a cada seed; `k5` usa as 5 primeiras das 10. No BloodMNIST, `frac10` é uma amostra estratificada por classe. O teste é sempre o oficial.
  - Normalização do ImageNet em todas as técnicas; augmentation de treino (recorte aleatório e espelhamento horizontal); validação e teste com Resize(256) e CenterCrop(224).
- **Como saber se deu certo:** os números do texto batem com o `README.md` e com o `configs/default.yaml`.
- **Se der errado:** se algo mudou na Fase 0, use o valor do `DECISOES.md`.

### Antes do M3 (até 05/11)

#### Passo A.2. Abrir o Colab e preparar a sessão (tarefa de rodar)

- **O que fazer:** abrir a sessão e deixar tudo pronto.
- **Onde:** a sua cópia de `notebooks/colab_runner.ipynb`, células 1 a 6.
- **Como:** ligue a GPU (**Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**). Confira `OWNER = "A"` na célula 1. Rode as células 1, 2, 3, 4, 5 e 6 em ordem.
- **Como saber se deu certo:** célula 2 mostra `GPU disponível`; célula 6 mostra `Git configurado para push.`
- **Se der errado:** veja a seção 7 e o Passo P.6.

#### Passo A.3. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas nos dados reais, com 1 época. Na primeira vez, isso também baixa os datasets para o Drive.
- **Onde:** célula 7.
- **Como:** rode a célula 7. Ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner A --smoke
  ```
- **Como saber se deu certo:** várias linhas `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/` (não são enviados ao GitHub).
- **Se der errado:** erro de download (conexão, `HTTP Error`): rode a célula de novo. Se persistir, apague a pasta `dl-projeto/data` do seu Drive e tente de novo.

#### Passo A.4. Rodar e analisar o notebook de verificação dos dados (tarefa de rodar e de conferir)

- **O que fazer:** conferir distribuição de classes, imagens de exemplo, separação treino/validação e se o teste é fixo.
- **Onde:** `notebooks/00_data_check.ipynb`, aberto no Colab pelo mesmo caminho do Passo P.3 (**Arquivo** > **Abrir notebook** > **GitHub**).
- **Como:** esse notebook ainda não tem uma célula de preparação para o Colab (seção 10). Crie uma célula **no topo** com o conteúdo abaixo, troque o `REPO_URL` pelo endereço real e rode-a primeiro:
  ```python
  import os, subprocess, sys
  from google.colab import drive, userdata

  drive.mount("/content/drive")
  os.environ["DATA_ROOT"] = "/content/drive/MyDrive/dl-projeto/data"
  REPO_URL = "https://github.com/USUARIO/REPOSITORIO.git"  # o mesmo da célula 1 do colab_runner
  REPO_DIR = "/content/repo"
  if not os.path.isdir(REPO_DIR):
      token = userdata.get("GITHUB_TOKEN")
      url = REPO_URL.replace("https://", f"https://x-access-token:{token}@")
      subprocess.run(["git", "clone", url, REPO_DIR], check=True)
  os.chdir(REPO_DIR)
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
  sys.path.insert(0, f"{REPO_DIR}/src")
  print("Pronto")
  ```
  Depois rode as outras células em ordem (**Ambiente de execução** > **Executar tudo** também funciona). Deixe `USE_FAKE = False` para usar os dados reais.
- **Como saber se deu certo:**
  - A tabela mostra `n_train` = 510 (k5), 1020 (k10), cerca de 1196 (frac10) e 11959 (frac100), com `n_test` = 6149 no Flowers102 e 3421 no BloodMNIST.
  - Aparece `OK: sem sobreposição e cenários menores contidos nos maiores.`
  - Aparece `flowers102: teste idêntico em 10 combinações (cenário, seed).` e `bloodmnist: teste idêntico em 8 combinações (cenário, seed).`
  - As grades de imagens mostram flores e células com cores naturais (não "negativas" nem acinzentadas).
- **Se der errado:** `ModuleNotFoundError: No module named 'tlsel'`: a célula de preparação não rodou ou deu erro. Se a sessão ficar sem memória (RAM) no BloodMNIST, reinicie (**Ambiente de execução** > **Reiniciar sessão**) e rode de novo. Anote no grupo qualquer `AssertionError`: indica problema nos dados.

#### Passo A.5. Escrever parágrafos de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** escrever um parágrafo para cada artigo: He et al. (2016), Yosinski et al. (2014) e Nilsback e Zisserman (2008).
- **Onde:** no documento compartilhado do grupo, e avisar a Pessoa B até **04/11 de manhã**.
- **Como:** em cada parágrafo: o que o artigo fez, o resultado principal e a ligação com o nosso trabalho (ResNet-18; transferibilidade de camadas; o dataset Flowers102). Inclua a referência completa.
- **Como saber se deu certo:** a Pessoa B confirma que recebeu.
- **Se der errado:** se não conseguir acesso a um artigo, avise o grupo cedo.

#### Passo A.6. Fazer a busca de learning rate (tarefa de rodar)

A busca testa 3 valores de learning rate por técnica e dataset e grava o melhor. **Faça a do
`lp` o quanto antes**: o grupo pode precisar dela para decidir o `lpft.lp_lr` antes da busca da
Pessoa B.

- **O que fazer:** rodar a busca de `scratch`, `lp` e `stages_34`.
- **Onde:** células 1 a 6 (preparação), depois célula 8.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner A
  ```
  Para fazer só o `lp` primeiro, crie uma célula nova e rode:
  ```
  !python -m tlsel.cli.lr_search --technique lp
  ```
  **No fim, rode a célula 10** para enviar os resultados.
- **Como saber se deu certo:** para cada técnica e dataset aparecem `Melhor LR para lp/flowers102: ... (val_f1_macro=...)` e `Gravado em .../configs/lr/lp.yaml`. No GitHub, depois da célula 10, existem `configs/lr/scratch.yaml`, `configs/lr/lp.yaml` e `configs/lr/stages_34.yaml`, cada um com uma linha para `bloodmnist` e outra para `flowers102`.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo: os valores já testados são pulados (`[pulando] ...`).

#### Passo A.7. Rodar o baseline inicial do `lp` no Flowers102 (tarefa de rodar)

- **O que fazer:** rodar 1 treino do `lp` no Flowers102 (seed 0) para o M3.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.run --dataset flowers102 --scenario k10 --technique lp --seed 0
  ```
  Depois rode a célula 10. Esse treino faz parte do plano: o lote do Passo A.8 vai pulá-lo.
- **Como saber se deu certo:** aparece `[ok] train flowers102/k10/lp/seed0  val_f1=...  test_f1=...` e o arquivo `results/runs/flowers102/k10/lp/seed0.json` fica no GitHub depois da célula 10. O `test_f1_macro` dentro dele é o número do baseline.
- **Se der errado:** `Erro: Não há learning rate definido`: a busca do Passo A.6 não terminou ou não foi enviada. Veja a seção 7.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo A.8. Rodar todos os treinos (tarefa de rodar)

- **O que fazer:** rodar `scratch`, `lp` e `stages_34` em todos os cenários e seeds (54 treinos).
- **Onde:** células 1 a 6, depois célula 9, depois célula 10.
- **Como:** na célula 9, escolha o dataset da vez e rode:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner A --dataset flowers102
  ```
  **Sempre rode a célula 10 antes de fechar o Colab.**
- **Como saber se deu certo:** `Pessoa A: N execuções no filtro, M a rodar.` no começo, `[ok] train ...` a cada treino e `Lote concluído.` no fim. A célula 11 mostra o progresso (`Pessoa A: x/72 concluídas`).
- **Se der errado:** desconexão no meio: rode de novo as células 1 a 6 e a 9. O que já terminou é pulado; só o treino interrompido recomeça. Outros erros: seção 7.

#### Passo A.9. Analisar a H1 (tarefa de conferir e de escrever)

- **O que fazer:** comparar `lp` com `ft` em cada dataset (usando os resultados da Pessoa B).
- **Onde:** tabelas geradas pela Pessoa D em `results/tables/summary_stats.csv` (média e IC 95% por técnica) e `results/tables/wilcoxon.csv` (linha `lp` vs `ft` de cada dataset). Texto no documento compartilhado.
- **Como:** compare a média do F1 macro de `lp` e `ft` em cada cenário. No `wilcoxon.csv`, olhe `mean_diff` (positivo = `lp` melhor) e `p_holm` (p-valor corrigido). Escreva se a H1 se confirma: no Flowers102, `lp` próximo de `ft`; no BloodMNIST, `ft` claramente melhor.
- **Como saber se deu certo:** o texto cita números das tabelas, com o cenário e o p-valor.
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (Passo D.9).

#### Passo A.10. Preencher o `REPRODUCIBILITY.md` (tarefa de escrever)

- **O que fazer:** marcar os itens do checklist e completar as informações.
- **Onde:** `REPRODUCIBILITY.md`, editado no GitHub (lápis > Commit changes).
- **Como:** troque `- [ ]` por `- [x]` em cada item conferido. Para registrar as versões das bibliotecas, rode numa célula nova do Colab (depois das células 1 a 6):
  ```
  !pip freeze > experiments/pip_freeze_A.txt
  !git add experiments/pip_freeze_A.txt
  ```
  e depois a célula 10. Peça às outras pessoas que façam o mesmo com a própria letra. Registre o modelo de GPU que cada um usou (aparece na célula 2).
- **Como saber se deu certo:** todos os itens marcados, e os arquivos `experiments/pip_freeze_*.txt` aparecem no GitHub.
- **Se der errado:** item que não pode ser marcado: escreva ao lado o que falta e avise o grupo.

---

## 5B. Pessoa B (fine-tuning e âncora externa)

Técnicas: `ft` e `lpft`. Total: 36 treinos e 12 execuções da busca de learning rate.
Também junta os trabalhos relacionados de todos.

**Onde entregar os textos:** o repositório **não** tem lugar para os textos da proposta e do
artigo. Usem um documento compartilhado do grupo (Google Docs ou Overleaf) com uma seção para
cada pessoa.

### Antes do M2 (até 01/11)

#### Passo B.1. Escrever a seção "Baseline" da proposta (tarefa de escrever)

- **O que fazer:** escrever a seção Baseline.
- **Onde:** no documento compartilhado do grupo, até 01/11.
- **Como:** cubra: treino do zero (`scratch`) e fine-tuning completo (`ft`) como baselines; a ResNet-18 publicada no artigo do MedMNIST como âncora externa no BloodMNIST; as duas referências manuais da seleção (`stages_34` e `stages_12`). A tabela de técnicas está no `README.md`.
- **Como saber se deu certo:** o texto cita as 4 coisas acima.
- **Se der errado:** dúvidas sobre as referências manuais: veja a linha correspondente no `DECISOES.md`.

### Antes do M3 (até 05/11)

#### Passo B.2. Abrir o Colab e preparar a sessão (tarefa de rodar)

- **O que fazer:** abrir a sessão e deixar tudo pronto.
- **Onde:** a sua cópia de `notebooks/colab_runner.ipynb`, células 1 a 6.
- **Como:** ligue a GPU (**Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**). Confira `OWNER = "B"` na célula 1. Rode as células 1, 2, 3, 4, 5 e 6 em ordem.
- **Como saber se deu certo:** célula 2 mostra `GPU disponível`; célula 6 mostra `Git configurado para push.`
- **Se der errado:** veja a seção 7 e o Passo P.6.

#### Passo B.3. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner B --smoke
  ```
- **Como saber se deu certo:** linhas `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/`.
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo B.4. Fazer a busca de learning rate (tarefa de rodar)

- **O que fazer:** rodar a busca de `ft` e `lpft`.
- **Onde:** células 1 a 6, depois célula 8, depois célula 10.
- **Como:** **antes**, confira se o grupo já decidiu o `lpft.lp_lr` e o `lpft.lp_epochs` no `configs/default.yaml` (Fase 0). O repositório **não** busca esses dois valores automaticamente: a busca do `lpft` varre só o learning rate da fase 2 (seção 10). Se o grupo combinou usar o learning rate escolhido para o `lp`, espere a Pessoa A enviar `configs/lr/lp.yaml`, ajuste o `lpft.lp_lr` (com registro no `DECISOES.md`) e só então rode. A célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner B
  ```
- **Como saber se deu certo:** `Melhor LR para ft/flowers102: ...` e `Gravado em .../configs/lr/ft.yaml` (o mesmo para `lpft` e `bloodmnist`). Depois da célula 10, `configs/lr/ft.yaml` e `configs/lr/lpft.yaml` aparecem no GitHub.
- **Se der errado:** se o `lpft.lp_lr` mudar **depois** da busca do `lpft`, a busca precisa ser refeita. Combine com o grupo antes de usar `--force`.

#### Passo B.5. Rodar o baseline inicial e comparar com o MedMNIST (tarefa de rodar e de conferir)

- **O que fazer:** rodar `ft` no BloodMNIST `frac100` com a seed 0 e comparar a acurácia com a ResNet-18 publicada no artigo do MedMNIST.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.run --dataset bloodmnist --scenario frac100 --technique ft --seed 0
  ```
  Para ver o número, rode numa célula nova:
  ```
  !python -c "import json; r = json.load(open('results/runs/bloodmnist/frac100/ft/seed0.json')); print('test_acc =', r['test_acc'], ' test_f1_macro =', r['test_f1_macro'])"
  ```
  Depois rode a célula 10. Esse treino faz parte do plano: o lote do Passo B.8 vai pulá-lo.
  No artigo do MedMNIST v2 (Yang et al., 2023, revista Scientific Data), procure a tabela de benchmarks, coluna BloodMNIST, métrica ACC, linhas "ResNet-18 (28)" e "ResNet-18 (224)". Anote o valor exato do artigo.
- **Como saber se deu certo:** o `test_acc` do nosso JSON fica perto do valor publicado (que é alto, por volta de 0,95). Diferenças pequenas são esperadas: lá a rede é treinada do zero por mais épocas e, no MedMNIST v2, as imagens de 224 são ampliadas a partir de 28 x 28, enquanto nós usamos imagens nativas de 224 e pesos do ImageNet.
- **Se der errado:** se o `test_acc` ficar **muito abaixo** (por exemplo, abaixo de 0,85), **avise o grupo**: pode ser problema no pipeline. Confira no JSON se `epochs_run` e `best_epoch` não são muito baixos e se o `lr` é o esperado.

#### Passo B.6. Escrever parágrafos de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** escrever um parágrafo para Kornblith et al. (2019) e outro para Kumar et al. (2022).
- **Onde:** no documento compartilhado do grupo.
- **Como:** em cada parágrafo: o que o artigo fez, o resultado principal e a ligação com o nosso trabalho (transferência do ImageNet; o LP-FT). Inclua a referência completa.
- **Como saber se deu certo:** os parágrafos estão no documento antes de 04/11.
- **Se der errado:** se não conseguir acesso a um artigo, avise o grupo cedo.

#### Passo B.7. Juntar a síntese de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** receber os parágrafos de todos (04/11 de manhã) e transformá-los em uma síntese única.
- **Onde:** no documento compartilhado do grupo, para o M3 de 05/11.
- **Como:** agrupe por tema (por exemplo: transferência de camadas; LP, FT e LP-FT; seleção de camadas; imagens médicas e datasets), tire repetições e termine dizendo o que o nosso trabalho acrescenta.
- **Como saber se deu certo:** todos os artigos citados pelo grupo aparecem, com referência completa.
- **Se der errado:** se faltar o parágrafo de alguém em 04/11, cobre no grupo no mesmo dia.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo B.8. Rodar todos os treinos (tarefa de rodar)

- **O que fazer:** rodar `ft` e `lpft` em todos os cenários e seeds (36 treinos).
- **Onde:** células 1 a 6, depois célula 9, depois célula 10.
- **Como:** na célula 9, escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner B --dataset flowers102
  ```
  O `bloodmnist/frac100` é o cenário mais demorado: deixe-o para sessões em que você possa acompanhar. **Sempre rode a célula 10 antes de fechar o Colab.**
- **Como saber se deu certo:** `[ok] train ...` a cada treino e `Lote concluído.` no fim. A célula 11 mostra `Pessoa B: x/48 concluídas`.
- **Se der errado:** desconexão no meio: rode de novo as células 1 a 6 e a 9. O que já terminou é pulado. Outros erros: seção 7.

#### Passo B.9. Analisar a H2 (tarefa de conferir e de escrever)

- **O que fazer:** comparar `lpft` com `ft`, inclusive o desvio padrão entre seeds.
- **Onde:** tabelas geradas pela Pessoa D: `results/tables/h2_std.csv` (desvio padrão de `lpft` e `ft` por cenário), `results/tables/summary_stats.csv` e `results/tables/wilcoxon.csv` (linha `lpft` vs `ft`); figura `figures/fig3_seed_std.png`.
- **Como:** a H2 se confirma se o `lpft` tem F1 igual ou maior que o `ft` **e** menor desvio padrão (no `h2_std.csv`, `std_ratio_lpft_ft` menor que 1), principalmente nos cenários com poucos dados.
- **Como saber se deu certo:** o texto cita os números por cenário e o p-valor corrigido (`p_holm`).
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (Passo D.9).

#### Passo B.10. Comparar com a âncora externa (tarefa de conferir e de escrever)

- **O que fazer:** comparar o `ft` (e o `lpft`) no BloodMNIST `frac100` com a acurácia publicada no MedMNIST.
- **Onde:** `results/tables/summary_stats.csv`, linhas `bloodmnist`, `frac100`, colunas `test_acc_mean` e `test_acc_ci95`.
- **Como:** escreva a média e o intervalo de confiança das 3 seeds ao lado do valor do artigo, e explique as diferenças de protocolo (Passo B.5).
- **Como saber se deu certo:** o texto tem os dois números e a explicação.
- **Se der errado:** se a diferença for grande, discuta com o grupo antes de escrever.

---

## 5C. Pessoa C (seleção automática)

Técnicas: `stages_12` e `stages_23`, mais a seleção automática nas variantes `warmup` e
`random_head`. Total: 36 treinos, 36 medições da seleção e 12 execuções da busca de learning rate.

**Onde entregar os textos:** o repositório **não** tem lugar para os textos da proposta e do
artigo. Usem um documento compartilhado do grupo (Google Docs ou Overleaf) com uma seção para
cada pessoa.

### Antes do M2 (até 03/11)

#### Passo C.1. Escrever a seção "Questão e objetivo" (tarefa de escrever)

- **O que fazer:** escrever P1, P2 e as hipóteses, ajustadas ao feedback do professor.
- **Onde:** no documento compartilhado do grupo, até 01/11.
- **Como:** use as perguntas e hipóteses do `README.md` (seção Visão geral) e incorpore o feedback: medição do gradiente depois do aquecimento da cabeça (com a cabeça aleatória como ablação), duas referências manuais e avaliação da P2 em cada par (cenário, seed). Essas decisões estão no `DECISOES.md`.
- **Como saber se deu certo:** as hipóteses H1, H2 e H3 estão escritas de forma que dê para dizer, com as tabelas, se foram confirmadas ou não.
- **Se der errado:** dúvidas sobre o feedback do professor: confira com o grupo antes de 01/11.

#### Passo C.2. Juntar a proposta e enviar para revisão (tarefa de escrever)

- **O que fazer:** juntar as seções de todos em uma proposta de 1 a 2 páginas e enviar para revisão em **02/11**.
- **Onde:** no documento compartilhado do grupo.
- **Como:** ordem sugerida: Questão e objetivo (C), Dados (A), Baseline (B), Métricas e Protocolo experimental (D), Divisão de tarefas (tabela do `README.md`, seção "Divisão de responsabilidades"). Corte repetições para caber em 2 páginas.
- **Como saber se deu certo:** todos revisam até 02/11 e a entrega acontece em 03/11.
- **Se der errado:** se faltar a seção de alguém em 01/11, cobre no grupo no mesmo dia.

### Antes do M3 (até 05/11)

#### Passo C.3. Abrir o Colab e preparar a sessão (tarefa de rodar)

- **O que fazer:** abrir a sessão e deixar tudo pronto.
- **Onde:** a sua cópia de `notebooks/colab_runner.ipynb`, células 1 a 6.
- **Como:** ligue a GPU (**Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**). Confira `OWNER = "C"` na célula 1. Rode as células 1, 2, 3, 4, 5 e 6 em ordem.
- **Como saber se deu certo:** célula 2 mostra `GPU disponível`; célula 6 mostra `Git configurado para push.`
- **Se der errado:** veja a seção 7 e o Passo P.6.

#### Passo C.4. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas e a seleção nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Para você, ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner C --smoke --include-selection
  ```
- **Como saber se deu certo:** linhas `[ok] seleção ...` e `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/`.
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo C.5. Conferir a seleção no BloodMNIST (tarefa de rodar e de conferir)

- **O que fazer:** rodar uma seleção de verdade no BloodMNIST e aprender a ler o resultado.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.select --dataset bloodmnist --scenario frac10 --seed 0 --variant warmup
  ```
  Para ver o arquivo gerado:
  ```
  !cat results/selection/bloodmnist/frac10/warmup/seed0.json
  ```
  Depois rode a célula 10 (essa medição faz parte do plano e será pulada no lote).
- **Como saber se deu certo:** aparece `[ok] seleção bloodmnist/frac10/warmup/seed0  ranking=[...]  escolhida=stages_..`. Como ler o JSON:
  - `scores`: o escore de cada estágio (`layer1` a `layer4`), isto é, a norma do gradiente dividida pela norma dos pesos, em média sobre `n_batches` batches. Todos devem ser positivos.
  - `ranking`: os estágios do maior para o menor escore.
  - `selected_technique`: a técnica correspondente aos 2 primeiros do ranking (por exemplo, `layer1` e `layer3` viram `stages_13`).
  - `warmup_epochs` e `warmup_lr`: o aquecimento da cabeça usado (na variante `random_head`, `0` e `null`).
- **Se der errado:** escores iguais a zero, negativos ou `NaN`, ou uma `selected_technique` que não bate com o ranking: avise o grupo, é problema no código.

#### Passo C.6. Escrever o parágrafo sobre Lee et al. (2023) (tarefa de escrever)

- **O que fazer:** escrever um parágrafo sobre Lee et al. (2023).
- **Onde:** no documento compartilhado do grupo, e avisar a Pessoa B até **04/11 de manhã**.
- **Como:** o que o artigo fez, o resultado principal e a ligação com a nossa seleção automática de blocos. Inclua a referência completa.
- **Como saber se deu certo:** a Pessoa B confirma que recebeu.
- **Se der errado:** se não conseguir acesso ao artigo, avise o grupo cedo.

#### Passo C.7. Fazer a busca de learning rate (tarefa de rodar)

- **O que fazer:** rodar a busca de `stages_12` e `stages_23`.
- **Onde:** células 1 a 6, depois célula 8, depois célula 10.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner C
  ```
  A seleção automática não precisa de learning rate.
- **Como saber se deu certo:** `Melhor LR para stages_12/flowers102: ...` e `Gravado em .../configs/lr/stages_12.yaml` (o mesmo para `stages_23` e `bloodmnist`). Depois da célula 10, os dois arquivos aparecem em `configs/lr/` no GitHub.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo; os valores já testados são pulados.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo C.8. Rodar a seleção e os treinos (tarefa de rodar)

- **O que fazer:** rodar as 36 medições da seleção (2 variantes x 18 pares) e os 36 treinos de `stages_12` e `stages_23`.
- **Onde:** células 1 a 6, depois célula 9, depois célula 10.
- **Como:** na célula 9, escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  Para você, a célula executa (a seleção roda primeiro, porque é rápida):
  ```
  !python -m tlsel.cli.run_batch --owner C --include-selection --dataset flowers102
  ```
  **Sempre rode a célula 10 antes de fechar o Colab.**
- **Como saber se deu certo:** `[ok] seleção ...` e `[ok] train ...` e, no fim, `Lote concluído.` A célula 11 mostra `Pessoa C: x/84 concluídas (busca de LR x/12; treinos x/36; seleção x/36)`.
- **Se der errado:** desconexão: rode de novo as células 1 a 6 e a 9; o que terminou é pulado. Outros erros: seção 7.

#### Passo C.9. Interpretar a P2 e a H3 (tarefa de conferir e de escrever)

- **O que fazer:** dizer se a seleção automática acerta a melhor combinação e se supera as referências.
- **Onde:** tabelas geradas pela Pessoa D: `results/tables/p2_summary.csv`, `results/tables/p2_per_seed.csv`, `results/tables/p2_stage_frequency.csv` e `results/tables/wilcoxon.csv` (linhas `auto_warmup` e `auto_random_head`); figuras `figures/fig4_selection_scores.png` e `figures/fig5_stage_combinations.png`.
- **Como:** no `p2_summary.csv`, para cada dataset, cenário e variante: `hit_rate` (fração de seeds em que a escolha foi a melhor das 6), `mean_rank` (1 é o melhor, 6 o pior), `mean_regret` (quanto de F1 se perdeu em relação à melhor). Compare `f1_selected` com `f1_stages_34`, `f1_stages_12` e `f1_random_expected` (a média das 6, isto é, uma escolha ao acaso). Compare `warmup` com `random_head` (a ablação).
- **Como saber se deu certo:** o texto responde à P2 com números e diz se a H3 se confirma.
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (Passo D.9). Avisos `medições ignoradas por falta de alguma das 6 combinações` indicam treinos `stages_*` faltando.

#### Passo C.10. Fazer a análise de erros (tarefa de rodar e de escrever)

- **O que fazer:** gerar as matrizes de confusão e o F1 por classe e comentar os erros.
- **Onde:** células 1 a 6 (depois que **todos** os treinos e seleções estiverem no GitHub), depois uma célula nova.
- **Como:**
  ```
  !python -m analysis.errors --results-root results --out figures
  !git add figures/ results/tables/
  ```
  Depois rode a célula 10 (ela não adiciona `figures/` sozinha, por isso o `git add` acima).
- **Como saber se deu certo:** aparecem `Figura: figures/errors_cm_bloodmnist_frac10.pdf / .png` (e as outras 3), a tabela dos 5 pares de classes mais confundidos por dataset e `Tabelas gravadas em results/tables`. Os arquivos ficam em `results/tables/errors_per_class_f1.csv` e `results/tables/errors_top_confusions.csv`. No Flowers102, a figura mostra só as 15 classes de pior F1.
- **Se der errado:** se faltar algum método numa figura, faltam treinos daquele cenário (confira com a célula 11).

---

## 5D. Pessoa D (protocolo e estatística)

Técnicas: `stages_13`, `stages_14` e `stages_24`. Total: 54 treinos e 18 execuções da busca de
learning rate. Também gera o plano, as tabelas e os gráficos.

**Onde entregar os textos:** o repositório **não** tem lugar para os textos da proposta e do
artigo. Usem um documento compartilhado do grupo (Google Docs ou Overleaf) com uma seção para
cada pessoa.

### Antes do M2 (até 01/11)

#### Passo D.1. Escrever as seções "Métricas" e "Protocolo experimental" (tarefa de escrever)

- **O que fazer:** escrever as duas seções.
- **Onde:** no documento compartilhado do grupo, até 01/11.
- **Como:**
  - Métricas: acurácia e F1 macro no teste; F1 macro na validação para early stopping e busca de learning rate; média, desvio padrão e IC 95% (t de Student) entre seeds; Wilcoxon pareado agrupando os cenários de cada dataset, com correção de Holm; para a P2, taxa de acerto, posição e regret.
  - Protocolo: seeds (0 a 4; 0 a 2 no `frac100`), busca de learning rate (3 valores, seed 0, cenário com menos dados), SGD com cosine, batch 64, early stopping com paciência 8 no F1 macro de validação, épocas máximas por cenário. Os valores estão no `configs/default.yaml`; as justificativas, no `DECISOES.md`.
- **Como saber se deu certo:** os números batem com o `configs/default.yaml` depois da Fase 0.
- **Se der errado:** se algo mudou na Fase 0, use o valor do `DECISOES.md`.

### Antes do M3 (até 05/11)

#### Passo D.2. Abrir o Colab e preparar a sessão (tarefa de rodar)

- **O que fazer:** abrir a sessão e deixar tudo pronto.
- **Onde:** a sua cópia de `notebooks/colab_runner.ipynb`, células 1 a 6.
- **Como:** ligue a GPU (**Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**). Confira `OWNER = "D"` na célula 1. Rode as células 1, 2, 3, 4, 5 e 6 em ordem.
- **Como saber se deu certo:** célula 2 mostra `GPU disponível`; célula 6 mostra `Git configurado para push.`
- **Se der errado:** veja a seção 7 e o Passo P.6.

#### Passo D.3. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner D --smoke
  ```
- **Como saber se deu certo:** linhas `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/`.
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo D.4. Gerar o plano de experimentos (tarefa de rodar)

- **O que fazer:** gerar a lista de todas as 276 execuções previstas.
- **Onde:** células 1 a 6 (a GPU não é necessária), depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.plan
  !git add experiments/plan.csv
  ```
  Depois rode a célula 10.
- **Como saber se deu certo:** aparece `276 execuções gravadas em .../experiments/plan.csv: 180 treinos, 60 buscas de LR, 36 seleções.` O arquivo `experiments/plan.csv` tem as colunas `owner, kind, dataset, scenario, technique, variant, seed, lr_value, status`.
- **Se der errado:** um número diferente de 276 indica que o `configs/default.yaml` ou o `configs/owners.yaml` mudou. Confira com o `DECISOES.md`.

#### Passo D.5. Mostrar ao grupo como acompanhar o status (tarefa de conferir)

- **O que fazer:** explicar a todos como ver o que falta.
- **Onde:** célula 11 do `colab_runner.ipynb` (ou uma célula nova).
- **Como:** para ver todas as pessoas:
  ```
  !python -m tlsel.cli.status
  ```
  Só uma pessoa, com todas as pendências:
  ```
  !python -m tlsel.cli.status --owner A --max-list -1
  ```
  Lembre ao grupo que o status lê o que está **nesta sessão do Colab**: rode antes a célula 4 (que traz do GitHub os resultados enviados pelos outros).
- **Como saber se deu certo:** antes dos treinos aparece `Geral: 0/276 concluídas, 276 pendentes.` e, por pessoa, `Pessoa A: 0/72`, `Pessoa B: 0/48`, `Pessoa C: 0/84`, `Pessoa D: 0/72`.
- **Se der errado:** se os números de alguém não sobem, essa pessoa provavelmente não rodou a célula 10.

#### Passo D.6. Testar as análises com resultados fictícios (tarefa de rodar)

- **O que fazer:** confirmar que todas as análises funcionam antes dos resultados reais.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !make analysis-fake
  ```
  Os resultados fictícios ficam em `results_fake/`, que nunca vai para o GitHub. **Nunca** use esses números no artigo.
- **Como saber se deu certo:** aparecem `276 arquivos de resultado fictícios gravados em results_fake`, tabelas impressas na tela e linhas `Figura: results_fake/figures/fig1_f1_vs_data.pdf / .png` até `fig5`, além das 4 figuras `errors_cm_*`. Para ver uma figura, rode `from IPython.display import Image; Image("results_fake/figures/fig1_f1_vs_data.png")` numa célula nova.
- **Se der errado:** copie o erro e mande no grupo.

#### Passo D.7. Escrever parágrafos de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** escrever um parágrafo para Raghu et al. (2019), Yang et al. (2023) e Acevedo et al. (2020).
- **Onde:** no documento compartilhado do grupo, e avisar a Pessoa B até **04/11 de manhã**.
- **Como:** o que cada artigo fez, o resultado principal e a ligação com o nosso trabalho (transferência para imagens médicas; o MedMNIST; o dataset de células sanguíneas). Inclua a referência completa.
- **Como saber se deu certo:** a Pessoa B confirma que recebeu.
- **Se der errado:** se não conseguir acesso a um artigo, avise o grupo cedo.

#### Passo D.8. Fazer a busca de learning rate (tarefa de rodar)

- **O que fazer:** rodar a busca de `stages_13`, `stages_14` e `stages_24`.
- **Onde:** células 1 a 6, depois célula 8, depois célula 10.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner D
  ```
- **Como saber se deu certo:** `Melhor LR para stages_13/flowers102: ...` e `Gravado em .../configs/lr/stages_13.yaml` (o mesmo para as outras técnicas e para `bloodmnist`). Depois da célula 10, os três arquivos aparecem em `configs/lr/` no GitHub.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo; os valores já testados são pulados.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo D.9. Rodar todos os treinos (tarefa de rodar)

- **O que fazer:** rodar `stages_13`, `stages_14` e `stages_24` em todos os cenários e seeds (54 treinos).
- **Onde:** células 1 a 6, depois célula 9, depois célula 10.
- **Como:** na célula 9, escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner D --dataset flowers102
  ```
  **Sempre rode a célula 10 antes de fechar o Colab.**
- **Como saber se deu certo:** `[ok] train ...` a cada treino e `Lote concluído.` no fim. A célula 11 mostra `Pessoa D: x/72 concluídas`.
- **Se der errado:** desconexão: rode de novo as células 1 a 6 e a 9; o que terminou é pulado. Outros erros: seção 7.

#### Passo D.10. Gerar tabelas, testes estatísticos, métricas da P2 e gráficos (tarefa de rodar)

- **O que fazer:** quando **todos** os resultados estiverem no GitHub (15/11), gerar todas as análises e compartilhar.
- **Onde:** células 1 a 6 (a célula 4 traz os resultados de todos), depois uma célula nova.
- **Como:** primeiro confira que nada falta:
  ```
  !python -m tlsel.cli.status --max-list 0
  ```
  Depois gere tudo e adicione os arquivos ao commit:
  ```
  !make analysis
  !git add figures/ results/
  ```
  e rode a célula 10.
- **Como saber se deu certo:** o status mostra `Geral: 276/276 concluídas`. O `make analysis` mostra `180 treinos em results/summary.csv`, `Completude: 276/276`, as tabelas na tela e as linhas `Figura: ...`. Ficam no GitHub: `results/summary.csv`, `results/completeness.csv`, `results/tables/` (`summary_stats.csv` e `.tex`, `wilcoxon.csv` e `.tex`, `h2_std.csv`, `p2_summary.csv` e `.tex`, `p2_per_seed.csv`, `p2_stage_frequency.csv`, `errors_*.csv`) e `figures/` (`fig1` a `fig5` e `errors_cm_*`, em PDF e PNG). Os arquivos `.tex` estão prontos para o artigo.
- **Se der errado:** se faltar algo, o `make analysis` ainda roda, mas com avisos (`Aviso: ...`). Veja no `results/completeness.csv` as linhas com `pending` e cobre os responsáveis. Para mostrar ao grupo, mande o link da pasta `figures/` e de `results/tables/` no GitHub.

---

## 6. Rotina de cada sessão no Colab

Faça isto **toda vez** que for rodar experimentos.

1. **Abrir:** abra a **sua cópia** de `colab_runner.ipynb` no Drive (Passo P.3).
2. **Ligar a GPU:** **Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**.
3. **Conferir a sua letra:** na célula 1, `OWNER = "A"` (ou B, C, D).
4. **Rodar as células 1 a 6, em ordem.** A célula 4 traz do GitHub tudo o que os outros enviaram.
5. **Rodar o trabalho do dia:** célula 8 (busca de learning rate, se ainda não terminou) e/ou célula 9 (treinos). A célula 7 (smoke) só precisa ser rodada na primeira sessão ou depois de mudanças no código.
6. **SEMPRE salvar o progresso antes de fechar:** rode a **célula 10**. Ela faz o commit e o push de `results/` e `configs/lr/`. O que você não enviar se perde quando o Colab fechar.
7. **Conferir:** rode a célula 11 para ver o que falta.

Se o Colab desconectar no meio: abra de novo, refaça os itens 2 a 4 e rode de novo a mesma
célula (8 ou 9). **O que já terminou é pulado** (aparece `[pulando] ...: já concluída`). Só a
execução que estava no meio recomeça do zero, porque o resultado só é gravado no fim.

Atenção: os resultados ficam no disco temporário do Colab até a célula 10. Se a sessão cair
**antes** da célula 10, os treinos concluídos naquela sessão se perdem e precisam ser refeitos.
Por isso, em sessões longas, rode a célula 10 de tempos em tempos (por exemplo, a cada hora),
interrompendo a célula 9 (botão de parar) e rodando-a de novo depois.

---

## 7. Problemas comuns

### O Colab desconectou

- **O que fazer:** abra o notebook de novo, ligue a GPU, rode as células 1 a 6 e depois a mesma célula que estava rodando (8 ou 9).
- **Como saber se deu certo:** aparecem linhas `[pulando] ...: já concluída` para o que já tinha terminado **e sido enviado** (célula 10).
- **Se der errado:** se tudo recomeça do zero, a célula 10 não tinha sido rodada antes da queda. Rode-a mais vezes nas próximas sessões.

### Acabou a cota de GPU

- **O que fazer:** o Colab gratuito limita o uso de GPU por dia. Espere o limite renovar (em geral, no dia seguinte) e continue de onde parou.
- **Alternativa:** outra pessoa do grupo com cota disponível pode rodar a sua parte. Os resultados são gravados pela técnica, não pela conta. Por exemplo, a Pessoa D pode rodar parte do lote da Pessoa A numa célula nova:
  ```
  !python -m tlsel.cli.run_batch --owner A --dataset bloodmnist
  ```
  e depois a célula 10. Combinem antes no grupo **quem roda o quê**, para duas pessoas não rodarem o mesmo treino.
- **Não faça:** treinos principais em CPU (ficam lentos demais).

### Erro de push ou conflito no git

- `! [rejected] ... (fetch first)`: alguém enviou algo antes de você. Rode a célula 10 de novo (ela faz `git pull --rebase` antes do push).
- `Authentication failed` ou `403`: o token expirou, foi apagado ou não tem permissão de escrita. Gere outro (Passo P.2), atualize o secret (Passo P.4) e rode a célula 6 de novo.
- `CONFLICT` ou "rebase in progress": não deveria acontecer, porque cada execução grava um arquivo diferente. Não tente resolver sozinho; numa célula nova rode `!git status`, copie a saída e mande no grupo. Seus resultados continuam no disco do Colab enquanto a sessão estiver aberta.

### Erro dizendo que falta o arquivo de learning rate

A mensagem é:
```
Erro: Não há learning rate definido para a técnica 'ft' no dataset 'bloodmnist' (.../configs/lr/ft.yaml). Rode antes a busca de LR:
  python -m tlsel.cli.lr_search --technique ft --dataset bloodmnist
```
- **Por quê:** os treinos usam o learning rate escolhido pela busca, gravado em `configs/lr/<tecnica>.yaml`.
- **O que fazer:** se a busca ainda não foi feita, rode a célula 8. Se já foi feita em outra sessão ou por outra pessoa, rode a célula 4 (para trazer o arquivo do GitHub). Se ela foi feita mas o arquivo não está no GitHub, a célula 10 não foi rodada naquela sessão.

### Resultado muito ruim ou estranho

- **O que conferir:** abra o JSON da execução (`results/runs/<dataset>/<cenario>/<tecnica>/seed<k>.json`, por exemplo com `!cat` numa célula) e olhe `lr`, `epochs_run`, `best_epoch`, `val_f1_macro` e `test_f1_macro`.
- **Sinais de problema:** F1 perto de 1 dividido pelo número de classes (por exemplo, perto de 0,01 no Flowers102 ou 0,12 no BloodMNIST), que é o nível de um chute; `best_epoch` igual a 1; ou valores muito diferentes entre seeds de um mesmo cenário.
- **Esperado:** o `scratch` (treino do zero) é bem pior que as outras técnicas, principalmente no Flowers102. Isso não é erro.
- **O que fazer:** **não apague** o arquivo e não use `--force` por conta própria. Avise o grupo com o caminho do JSON. Se o grupo decidir refazer, registre no `DECISOES.md`.

### Aparece "CUDA out of memory"

- **O que fazer:** **Ambiente de execução** > **Reiniciar sessão**, depois rode as células 1 a 6 e a célula que deu erro. Confira em **Ambiente de execução** > **Gerenciar sessões** se não há outro notebook seu usando a GPU e encerre-o.
- **Se persistir:** avise o grupo. Diminuir o `training.batch_size` no `configs/default.yaml` muda o protocolo para todos e precisa de decisão do grupo e registro no `DECISOES.md`.

---

## 8. Checklists por marco

### Pessoa A

- **M2 (01/11):**
  - [ ] Seção "Dados" no documento do grupo
  - [ ] Preparação (seção 3) concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Notebook `00_data_check.ipynb` rodado, sem `AssertionError`, e comentado no grupo
  - [ ] Parágrafos de He et al. (2016), Yosinski et al. (2014) e Nilsback e Zisserman (2008) enviados à Pessoa B (04/11)
  - [ ] `configs/lr/scratch.yaml`, `configs/lr/lp.yaml` e `configs/lr/stages_34.yaml` no GitHub
  - [ ] `results/runs/flowers102/k10/lp/seed0.json` no GitHub
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa A: 72/72 concluídas` (até 15/11)
  - [ ] Análise da H1 escrita
  - [ ] `REPRODUCIBILITY.md` preenchido

### Pessoa B

- **M2 (01/11):**
  - [ ] Seção "Baseline" no documento do grupo
  - [ ] Preparação (seção 3) concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafos de Kornblith et al. (2019) e Kumar et al. (2022) escritos
  - [ ] Síntese única de trabalhos relacionados pronta
  - [ ] `lpft.lp_lr` e `lpft.lp_epochs` decididos e registrados no `DECISOES.md`
  - [ ] `configs/lr/ft.yaml` e `configs/lr/lpft.yaml` no GitHub
  - [ ] `results/runs/bloodmnist/frac100/ft/seed0.json` no GitHub e comparado com o MedMNIST
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa B: 48/48 concluídas` (até 15/11)
  - [ ] Análise da H2 escrita
  - [ ] Comparação com a âncora externa escrita

### Pessoa C

- **M2 (01/11 a 03/11):**
  - [ ] Seção "Questão e objetivo" no documento do grupo (01/11)
  - [ ] Proposta consolidada enviada para revisão (02/11)
  - [ ] Preparação (seção 3) concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafo de Lee et al. (2023) enviado à Pessoa B (04/11)
  - [ ] `results/selection/bloodmnist/frac10/warmup/seed0.json` no GitHub e explicado ao grupo
  - [ ] `configs/lr/stages_12.yaml` e `configs/lr/stages_23.yaml` no GitHub
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa C: 84/84 concluídas` (até 15/11)
  - [ ] Interpretação da P2 e da H3 escrita
  - [ ] Figuras `errors_cm_*` e tabelas `errors_*.csv` geradas e comentadas

### Pessoa D

- **M2 (01/11):**
  - [ ] Seções "Métricas" e "Protocolo experimental" no documento do grupo
  - [ ] Preparação (seção 3) concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafos de Raghu et al. (2019), Yang et al. (2023) e Acevedo et al. (2020) enviados à Pessoa B (04/11)
  - [ ] `experiments/plan.csv` no GitHub (276 execuções) e status explicado ao grupo
  - [ ] `make analysis-fake` rodado sem erro
  - [ ] `configs/lr/stages_13.yaml`, `configs/lr/stages_14.yaml` e `configs/lr/stages_24.yaml` no GitHub
- **M4 (15/11 a 19/11):**
  - [ ] Célula 11: `Pessoa D: 72/72 concluídas` (até 15/11)
  - [ ] `Geral: 276/276 concluídas` antes de gerar as análises
  - [ ] `make analysis` rodado e `results/tables/` e `figures/` no GitHub (16 e 17/11)

---

## 9. Glossário

- **Repositório:** a pasta do projeto guardada no GitHub, com todo o histórico de mudanças.
- **Commit:** um "ponto de salvamento" no histórico do repositório, com uma mensagem dizendo o que mudou.
- **Push:** enviar os seus commits do Colab (ou do computador) para o GitHub.
- **Pull:** trazer do GitHub os commits que os outros enviaram.
- **Seed:** um número que fixa a aleatoriedade. A mesma seed gera a mesma amostra de dados e a mesma inicialização do modelo, o que permite comparar técnicas de forma justa.
- **Learning rate:** o tamanho do passo que o otimizador dá a cada atualização dos pesos. Alto demais, o treino diverge; baixo demais, o treino não avança.
- **Época:** uma passada completa por todas as imagens de treino.
- **Early stopping:** parar o treino quando o F1 macro na validação não melhora por algumas épocas seguidas (a "paciência") e voltar para os pesos da melhor época.
- **Validação:** imagens separadas do treino, usadas para escolher o learning rate e decidir quando parar. Nunca são usadas para treinar.
- **Teste:** imagens usadas só no fim, uma vez, para medir o resultado que vai para o artigo.
- **F1 macro:** a média, entre as classes, do F1 de cada classe (o F1 combina precisão e revocação). Dá o mesmo peso a classes pequenas e grandes, por isso é melhor que a acurácia quando as classes são desbalanceadas.
- **Smoke test:** um teste rápido (1 época, poucos batches) só para ver se o caminho inteiro funciona sem erro. Os números dele não têm significado.
- **GPU:** placa de vídeo usada para acelerar o treino de redes neurais. No Colab, em geral uma Tesla T4.

---

## 10. Pendências do repositório

Itens pedidos no `BRIEF_REPOSITORIO.md` (ou necessários para este guia) que ainda não estão
implementados ou não foram testados:

1. **Busca de `lpft.lp_lr` e `lpft.lp_epochs`.** A busca de learning rate do `lpft` varre só o learning rate da fase 2. O `lp_lr` e o `lp_epochs` são valores fixos do `configs/default.yaml`, e o `lp_lr` é **um único valor para os dois datasets**. Para usar valores diferentes por dataset, ou buscá-los automaticamente, é preciso mudar o código.
2. **Datasets reais nunca rodados.** O `make smoke-real` e os carregadores do Flowers102 e do BloodMNIST não foram executados (exigem download). O primeiro teste real é o smoke da célula 7 no Colab.
3. **Caminho em GPU não testado.** A precisão mista e o uso de CUDA só foram testados em CPU.
4. **Repositório ainda não publicado.** A pasta ainda não é um repositório git nem está no GitHub (Passo P.0), e o `REPO_URL` da célula 1 do `colab_runner.ipynb` ainda é `USUARIO/REPOSITORIO`.
5. **Link do artigo** no `README.md` ainda é um marcador (`ADICIONAR_LINK_DO_ARTIGO`).
6. **Notebooks `00_data_check.ipynb` e `01_analysis.ipynb` sem preparação para o Colab.** Eles supõem o repositório já clonado e instalado; no Colab, é preciso colar a célula de preparação do Passo A.4. O `00_data_check` só foi testado com o dataset `fake`; o `colab_runner` e o `01_analysis` não foram executados.
7. **A célula 10 não envia `figures/` nem `experiments/`.** Ela só faz `git add results/ configs/lr/`. Por isso os Passos C.10, D.4 e D.10 e A.10 incluem um `git add` extra.
8. **Não há opção para rodar só a seleção no lote.** O `run_batch --include-selection` roda a seleção e os treinos da Pessoa C juntos (a seleção primeiro). Para rodar só a seleção, use `tlsel.cli.select` para cada (dataset, cenário, seed).
9. **Comparação com a âncora externa do MedMNIST é manual.** Não há script que leia o valor publicado; a Pessoa B compara à mão (Passos B.5 e B.10).
10. **Versões das bibliotecas do Colab não são gravadas automaticamente.** Os JSON gravam só as versões do `torch` e do `torchvision`; o `pip freeze` é manual (Passo A.10).
11. **Não há célula de testes no `colab_runner.ipynb`.** O `make test` e o `make smoke` da Fase 0 rodam numa célula nova criada à mão (Passos 0.1 e 0.2).
12. **Resultados só ficam salvos depois da célula 10.** Os treinos são gravados no disco temporário do Colab (dentro do repositório clonado), não no Drive. Se a sessão cair antes da célula 10, os treinos daquela sessão se perdem (seção 6).
13. **Restrição do token fine-grained.** Ele não funciona em repositório pessoal de outra pessoa; por isso o Passo P.0 recomenda uma organização. Se o grupo preferir um repositório pessoal, cada colaborador precisará de um token clássico com o escopo `repo`, que dá acesso a todos os repositórios da pessoa.
