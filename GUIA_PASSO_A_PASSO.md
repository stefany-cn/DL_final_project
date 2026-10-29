# Guia passo a passo do grupo

Este guia diz a cada pessoa (A, B, C e D) **o que fazer, em que ordem, em quais arquivos mexer e como saber se deu certo**. Você não precisa entender o repositório inteiro. Leia as seções 1 a 4, depois só a **sua** seção (5A, 5B, 5C ou 5D) e use as seções 6 a 10 quando precisar.

Sumário:

- [1. Leia isto primeiro](#1-leia-isto-primeiro)
- [2. Arquivos que ninguém deve alterar sozinho](#2-arquivos-que-ninguém-deve-alterar-sozinho)
- [3. Preparação (todos, uma vez só)](#3-preparação-todos-uma-vez-só)
- [4. Fase 0 (todos juntos, até 29/10)](#4-fase-0-todos-juntos-até-2910)
- [5A. Pessoa A (dados e baselines simples)](#5a-pessoa-a-dados-e-baselines-simples)
- [5B. Pessoa B (fine-tuning e âncora externa)](#5b-pessoa-b-fine-tuning-e-âncora-externa)
- [5C. Pessoa C (seleção automática)](#5c-pessoa-c-seleção-automática)
- [5D. Pessoa D (protocolo e estatística)](#5d-pessoa-d-protocolo-e-estatística)
- [6. Rotina de cada sessão no Colab](#6-rotina-de-cada-sessão-no-colab)
- [7. Rodar localmente na sua GPU (opcional)](#7-rodar-localmente-na-sua-gpu-opcional)
- [8. Problemas comuns](#8-problemas-comuns)
- [9. Checklists por marco](#9-checklists-por-marco)
- [10. Glossário](#10-glossário)
- [11. Pendências do repositório](#11-pendências-do-repositório)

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

Este é o guia completo, com as quatro pessoas. Se preferir, cada pessoa tem um guia só seu,
com apenas o que precisa, na pasta `guias/` (`GUIA_PESSOA_A.md` a `GUIA_PESSOA_D.md`).

Pastas e arquivos que alguém vai usar:

- `notebooks/colab_runner.ipynb`: o notebook que todos usam para rodar os experimentos.
- `notebooks/00_data_check.ipynb`: verificação dos dados (só a Pessoa A).
- `configs/default.yaml`: todos os valores do experimento (épocas, batch size etc.). Só se muda na Fase 0.
- `configs/lr/`: o learning rate escolhido para cada técnica. É preenchido sozinho pela busca de learning rate.
- `results/`: os resultados de cada execução, um arquivo por execução. É preenchido e enviado ao GitHub sozinho.
- `figures/`: os gráficos do artigo (gerados pela Pessoa D no M4).
- `DECISOES.md` e `REPRODUCIBILITY.md`: registro de decisões e checklist de reprodutibilidade.

Todo o resto (`src/`, `tests/`, `analysis/`, `experiments/`, `Makefile`, `pyproject.toml` etc.)
pode ser ignorado. Os comandos deste guia já usam esses arquivos por você.

**Onde rodar os comandos.** Quase tudo roda em uma **célula do Colab**. Para criar uma célula
nova, clique em "+ Código", cole o comando e aperte Shift+Enter. Nas células do Colab, os
comandos começam com `!`. Se você tiver uma placa de vídeo NVIDIA, pode rodar os mesmos
comandos no **terminal do computador**, sem o `!` (veja a seção "Rodar localmente na sua GPU").

**Termos técnicos.** Palavras como commit, push, seed, learning rate e F1 macro estão
explicadas no Glossário, no fim deste guia.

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
2. Registre a mudança no `DECISOES.md` (data, decisão, motivo, responsável). O formato está no Passo 0.3 da Fase 0.
3. **Nunca** apague nem edite à mão arquivos dentro de `results/` ou `configs/lr/`. Eles são gerados pelos comandos.
4. Não use a opção `--force` (que refaz execuções já concluídas) sem combinar com o grupo.

---

## 3. Preparação (todos, uma vez só)

O repositório do grupo já está no GitHub: `https://github.com/stefany-cn/DL_final_project`.

O repositório pertence à conta pessoal `stefany-cn`, e as outras três pessoas entram como
**colaboradoras**. Isso muda o tipo de token que cada uma usa:

| Quem | Token | Por quê |
|---|---|---|
| A dona do repositório (conta `stefany-cn`) | **Fine-grained** (Passo P.2a) | Dá para limitar o token só a este repositório. |
| As outras três pessoas (colaboradoras) | **Clássico** (Passo P.2b) | O GitHub não deixa usar token fine-grained no repositório pessoal de outra pessoa. |

> **Cuidado com o token clássico.** Ele não pode ser limitado a um repositório: dá acesso a
> **todos** os repositórios que a sua conta pode acessar. Por isso: use uma validade curta
> (até o fim do projeto), guarde-o **só** nos Secrets do Colab, nunca em uma célula, arquivo
> ou mensagem, e apague-o no GitHub quando o projeto terminar (Passo P.7).

### Passo P.0. Convidar os colegas (só a dona do repositório)

- **O que fazer:** dar acesso de escrita no repositório às outras três pessoas.
- **Onde:** no site do GitHub, logada na conta `stefany-cn`.
- **Como:** abra `https://github.com/stefany-cn/DL_final_project` > **Settings** > **Collaborators** (no menu da esquerda) > **Add people**. Digite o usuário ou o e-mail do GitHub de cada colega e clique em **Add ... to this repository**. Em repositório pessoal, todo colaborador já recebe permissão de escrita; não há papel para escolher.
- **Como saber se deu certo:** os três aparecem na lista de **Collaborators**, primeiro como "Pending invite" e, depois que aceitarem (Passo P.1), sem o aviso.
- **Se der errado:** se o GitHub pedir a sua senha ou um código de confirmação, é normal (é uma ação protegida). Se não achar a pessoa pelo nome, peça o usuário exato dela.

### Passo P.1. Ter uma conta no GitHub e aceitar o convite (colaboradoras)

- **O que fazer:** entrar no GitHub e aceitar o convite do repositório.
- **Onde:** https://github.com e o seu e-mail.
- **Como:** se não tiver conta, clique em **Sign up** e crie uma. Depois abra o e-mail de convite (ou https://github.com/notifications) e clique em **Accept invitation**.
- **Como saber se deu certo:** você consegue abrir `https://github.com/stefany-cn/DL_final_project` e vê o botão **Code** (verde).
- **Se der errado:** se o convite expirou ou não chegou, peça para a dona do repositório enviar de novo (Passo P.0) e confira se ela usou o seu usuário correto.

### Passo P.2a. Criar o token fine-grained (só a dona do repositório)

O token é uma "senha" que permite ao Colab enviar resultados para o repositório.

- **O que fazer:** criar um token fine-grained com permissão de escrita só neste repositório.
- **Onde:** no site do GitHub, logada na conta `stefany-cn`.
- **Como:**
  1. Clique na sua foto (canto superior direito) > **Settings**.
  2. No menu da esquerda, lá embaixo: **Developer settings** > **Personal access tokens** > **Fine-grained tokens** > **Generate new token**.
  3. **Token name:** `colab-dl`. **Expiration:** escolha uma data depois de 30/11.
  4. **Resource owner:** a sua conta (`stefany-cn`).
  5. **Repository access:** **Only select repositories** e selecione só `DL_final_project`.
  6. **Permissions** > **Repository permissions** > **Contents**: **Read and write**. Não mexa em mais nada.
  7. Clique em **Generate token** e **copie o token** (começa com `github_pat_`). Ele só aparece uma vez.
- **Como saber se deu certo:** o token aparece na lista de Fine-grained tokens.
- **Se der errado:** perdeu o token: apague-o e gere outro.

### Passo P.2b. Criar o token clássico (as outras três pessoas)

- **O que fazer:** criar um token clássico com permissão para enviar ao repositório.
- **Onde:** no site do GitHub, logada na **sua** conta (depois de aceitar o convite no Passo P.1).
- **Como:**
  1. Clique na sua foto (canto superior direito) > **Settings**.
  2. No menu da esquerda, lá embaixo: **Developer settings** > **Personal access tokens** > **Tokens (classic)** > **Generate new token** > **Generate new token (classic)**. O GitHub pode pedir sua senha ou um código.
  3. **Note** (nome do token): `colab-dl`.
  4. **Expiration:** **Custom** e escolha uma data logo depois do fim do projeto (por exemplo, 30/11). Não escolha "No expiration".
  5. **Select scopes:** marque **só** a caixa `repo` (ela marca sozinha as subcaixas). Não marque mais nada.
  6. Clique em **Generate token** no fim da página e **copie o token** (começa com `ghp_`). Ele só aparece uma vez.
- **Como saber se deu certo:** o token aparece em **Tokens (classic)** com o escopo `repo` e a data de validade escolhida.
- **Se der errado:**
  - A opção "Tokens (classic)" não aparece: confira se está em **Developer settings** da sua conta (e não nas configurações do repositório).
  - Perdeu o token ou ele vazou (por exemplo, colado num chat): apague-o em **Tokens (classic)** > **Delete** e gere outro.
  - Mais tarde, o push falha com `403` ou `Permission denied`: o convite do Passo P.1 ainda não foi aceito, ou faltou marcar `repo`.

### Passo P.3. Abrir o notebook do Colab a partir do GitHub

- **O que fazer:** abrir `notebooks/colab_runner.ipynb` no Colab e salvar uma cópia no seu Drive.
- **Onde:** https://colab.research.google.com
- **Como:**
  1. No Colab, menu **Arquivo** > **Abrir notebook** > aba **GitHub**.
  2. Marque **Incluir repositórios particulares** e autorize o Colab no GitHub quando pedir.
  3. Escolha o repositório do grupo e clique em `notebooks/colab_runner.ipynb`.
  4. Menu **Arquivo** > **Salvar uma cópia no Drive**. A partir de agora, abra sempre essa cópia (ela guarda a sua letra na célula 1).
- **Como saber se deu certo:** o notebook abre com o título "Execução dos experimentos no Google Colab" e as seções numeradas de 1 a 11 (mais uma seção "Fase 0" depois da 6).
- **Se der errado:** o repositório não aparece na lista: confira se marcou "Incluir repositórios particulares" e se aceitou o convite (Passo P.1).

### Passo P.4. Guardar o token nos Secrets do Colab

- **O que fazer:** guardar o token com o nome `GITHUB_TOKEN`, que é o nome que o notebook procura.
- **Onde:** no notebook aberto no Colab, barra lateral da esquerda, ícone de **chave** ("Secrets").
- **Como:** clique em **Adicionar novo secret**. Em **Nome**, escreva exatamente `GITHUB_TOKEN`. Em **Valor**, cole o token (o fine-grained da dona ou o clássico das colaboradoras; o notebook funciona igual com os dois). Ative a chave **Acesso ao notebook**.
- **Como saber se deu certo:** o secret `GITHUB_TOKEN` aparece na lista com o acesso ativado. Na primeira vez que o notebook usar o token, o Colab pergunta se pode dar acesso: clique em **Conceder acesso**.
- **Se der errado:** nunca cole o token dentro de uma célula do notebook. Se fez isso por engano, apague o token no GitHub e gere outro.

### Passo P.5. Escolher a GPU

A GPU é a placa que deixa os treinos muito mais rápidos.

- **O que fazer:** ligar a GPU no Colab.
- **Onde:** menu **Ambiente de execução** > **Alterar o tipo de ambiente de execução**.
- **Como:** em **Acelerador de hardware**, escolha **GPU T4** e clique em **Salvar**.
- **Como saber se deu certo:** a célula 2 do notebook mostra `GPU disponível: Tesla T4`.
- **Se der errado:** a célula 2 mostra `ATENÇÃO: sem GPU`. Faça o passo de novo. Se o Colab disser que não há GPU disponível, veja "Acabou a cota de GPU" na seção Problemas comuns.

### Passo P.6. Preencher a célula 1 e montar o Drive (primeira sessão)

- **O que fazer:** preencher seus dados na célula 1 e rodar as células 1 a 6 pela primeira vez.
- **Onde:** `notebooks/colab_runner.ipynb` (a sua cópia no Drive), células 1 a 6.
- **Como:** na célula 1, troque:
  ```python
  OWNER = "A"  # troque pela sua letra: A, B, C ou D
  GIT_NAME = "Seu Nome"
  GIT_EMAIL = "seu-email@exemplo.com"
  ```
  Confira se `REPO_URL` é `https://github.com/stefany-cn/DL_final_project.git`. Não mude o `DRIVE_PROJECT`. Depois rode as células 1, 2, 3, 4, 5 e 6, uma de cada vez (Shift+Enter). Na célula 3, o Colab pede permissão para acessar o Google Drive: escolha sua conta e clique em **Permitir**.
- **Como saber se deu certo:**
  - Célula 3: `DATA_ROOT = /content/drive/MyDrive/dl-projeto/data` e `BACKUP_ROOT = /content/drive/MyDrive/dl-projeto/backup`. Ela também grava, no seu Drive, o arquivo `dl-projeto/colab_settings.json`, que os outros notebooks usam para achar o repositório.
  - Célula 4: termina mostrando o último commit (uma linha com um código curto e uma mensagem).
  - Célula 6: `Git configurado para push.`
- **Se der errado:**
  - Célula 4 com `Authentication failed` ou `Repository not found`: o token está errado, vencido ou sem permissão (colaboradoras: escopo `repo` marcado e convite aceito), veja os Passos P.1, P.2a/P.2b e P.4.
  - Célula 6 com `AssertionError: Defina o segredo GITHUB_TOKEN`: o secret não existe, tem outro nome ou está sem "Acesso ao notebook" (Passo P.4).

### Passo P.7. Apagar o token no fim do projeto (todos, depois de 19/11)

- **O que fazer:** apagar o token, para ele não continuar dando acesso à sua conta. É mais importante ainda para o token clássico, que vale para todos os seus repositórios.
- **Onde:** no GitHub, **Settings** > **Developer settings** > **Personal access tokens** > **Tokens (classic)** (colaboradoras) ou **Fine-grained tokens** (dona).
- **Como:** clique no token `colab-dl` > **Delete** e confirme. No Colab, apague também o secret `GITHUB_TOKEN` (ícone de chave > lixeira).
- **Como saber se deu certo:** o token some da lista.
- **Se der errado:** se esquecer, ele para de funcionar sozinho na data de validade escolhida no Passo P.2a ou P.2b.

---

## 4. Fase 0 (todos juntos, até 29/10)

Na Fase 0, o grupo confere o código, decide os valores do experimento e "congela" o protocolo.
Depois disso, ninguém muda nada sem avisar (veja "Arquivos que ninguém deve alterar sozinho").

### Passo 0.1. Rodar os testes automáticos e o smoke test (tarefa de conferir)

O smoke test é um teste rápido do caminho completo (dados, treino, avaliação e gravação), com
dados sintéticos e sem download.

- **O que fazer:** confirmar que o código funciona na sua sessão do Colab.
- **Onde:** `notebooks/colab_runner.ipynb`, célula **"Fase 0: testes automáticos e smoke test sintético"** (logo depois da célula 6).
- **Como:** rode as células 1 a 6 e depois a célula "Fase 0". Ela executa:
  ```
  !make test
  !make smoke
  ```
- **Como saber se deu certo:**
  - O `make test` termina com uma linha como `67 passed in ...s`, sem nenhum `failed`.
  - O `make smoke` termina com `Smoke concluído em ...s; 21 arquivos JSON verificados em /content/.../results_smoke.` (o número é maior se a célula 7 já tiver rodado antes, porque ela grava na mesma pasta). Esses arquivos nunca vão para o GitHub.
- **Se der errado:** se aparecer `failed` ou `error`, copie a mensagem e mande no grupo. Não comece os treinos até resolver.

### Passo 0.2. Revisar os valores marcados "Fase 0" (tarefa de conferir, todos juntos)

- **O que fazer:** em uma reunião, ler e decidir os valores do experimento.
- **Onde:** `configs/default.yaml` (abra no GitHub para ler) e `DECISOES.md`.
- **Como:** revisem juntos estes blocos do `configs/default.yaml` (os que têm o comentário `# Fase 0`) e mais as épocas e seeds dos cenários:

  | Bloco | Valores atuais |
  |---|---|
  | `transforms` | imagem 224, Resize 256, recorte aleatório com `scale` [0,8, 1,0], espelhamento horizontal |
  | `training` | SGD, momentum 0,9, weight decay 1e-4, cosine, batch 64, paciência 8, precisão mista, 2 workers |
  | `lpft` | `lp_epochs: 10` (o learning rate da fase 1, `lp_lr`, é escolhido na busca de LR) |
  | `selection` | `warmup_epochs: 3`, `warmup_lr: 1.0e-2`, `n_batches: 10`, `augment: false` |
  | `lr_search` | `lp`: [1e-3, 1e-2, 1e-1]; demais: [1e-4, 1e-3, 1e-2]; no `lpft`, duas etapas: o `lp_lr` com a grade do `lp` e depois o LR da fase 2 com a grade padrão |
  | `datasets` | `max_epochs`: k5 e k10 = 50, frac10 = 30, frac100 = 15; seeds 0 a 4 (0 a 2 no frac100) |

  Decidam também as linhas "A confirmar na Fase 0" do `DECISOES.md`. Uma pede atenção: no `lpft`, as épocas da fase 1 são somadas ao máximo de épocas da fase 2.

  Para mudar um valor: no GitHub, abra `configs/default.yaml`, clique no **lápis** (Edit this file), troque só o número, mantendo os espaços do começo da linha, e clique em **Commit changes**. Exemplo (mudar a paciência de 8 para 10):
  ```yaml
    early_stopping_patience: 10   # monitorando o F1 macro na validação
  ```
- **Como saber se deu certo:** depois da mudança, rode a célula 4 (para trazer a mudança para o Colab) e a célula "Fase 0" de novo. Os testes devem continuar passando.
- **Se der errado:** se os testes quebrarem depois da mudança, o arquivo provavelmente ficou com a indentação errada. Desfaça a mudança no GitHub (abra o arquivo > **History** > compare) ou peça ajuda no grupo.

### Passo 0.3. Registrar as decisões no `DECISOES.md` (tarefa de escrever)

- **O que fazer:** marcar cada decisão como confirmada ou alterada.
- **Onde:** `DECISOES.md`, editado no GitHub (lápis > Commit changes).
- **Como:** em cada linha, troque `**A confirmar na Fase 0.**` por `**Confirmada.**` e atualize a data. Se mudaram algo, escreva a nova decisão. Exemplo de linha preenchida:
  ```
  | 2026-10-29 | **Confirmada.** Paciência do early stopping aumentada de 8 para 10 épocas (`training.early_stopping_patience`). | Com 5 imagens por classe, a validação oscila muito e 8 épocas pararam cedo demais no smoke real. | Grupo (reunião de 29/10) |
  ```
- **Como saber se deu certo:** no GitHub, o `DECISOES.md` mostra a tabela formatada, sem linhas quebradas.
- **Se der errado:** se a tabela aparecer quebrada, confira se a linha começa e termina com `|` e tem 4 colunas.

### Passo 0.4. Congelar o protocolo (uma pessoa, no fim da Fase 0)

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
- **Se der errado:** veja o Passo P.6 e a seção Problemas comuns.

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
- **Como:** ligue a GPU (não é obrigatório, mas acelera) e rode primeiro a célula **"Preparação"**, que monta o Drive, clona o repositório e instala tudo. Ela lê o endereço do repositório do arquivo `dl-projeto/colab_settings.json` do seu Drive, gravado pela célula 3 do `colab_runner.ipynb`; por isso, rode antes, pelo menos uma vez, as células 1 a 3 do `colab_runner.ipynb` (Passo A.2). Depois rode as outras células em ordem (**Ambiente de execução** > **Executar tudo** também funciona). Deixe `USE_FAKE = False` para usar os dados reais.
- **Como saber se deu certo:**
  - A célula de preparação termina com `Pronto. Pasta de trabalho: /content/DL_final_project`.
  - A tabela mostra `n_train` = 510 (k5), 1020 (k10), cerca de 1196 (frac10) e 11959 (frac100), com `n_test` = 6149 no Flowers102 e 3421 no BloodMNIST.
  - Aparece `OK: sem sobreposição e cenários menores contidos nos maiores.`
  - Aparece `flowers102: teste idêntico em 10 combinações (cenário, seed).` e `bloodmnist: teste idêntico em 8 combinações (cenário, seed).`
  - As grades de imagens mostram flores e células com cores naturais (não "negativas" nem acinzentadas).
- **Se der errado:**
  - `FileNotFoundError: Não encontrei .../colab_settings.json`: rode as células 1 a 3 do `colab_runner.ipynb` uma vez e tente de novo.
  - Se a sessão ficar sem memória (RAM) no BloodMNIST, reinicie (**Ambiente de execução** > **Reiniciar sessão**) e rode de novo.
  - Qualquer `AssertionError` indica problema nos dados: anote e avise o grupo.

#### Passo A.5. Escrever parágrafos de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** escrever um parágrafo para cada artigo: He et al. (2016), Yosinski et al. (2014) e Nilsback e Zisserman (2008).
- **Onde:** no documento compartilhado do grupo, e avisar a Pessoa B até **04/11 de manhã**.
- **Como:** em cada parágrafo: o que o artigo fez, o resultado principal e a ligação com o nosso trabalho (ResNet-18; transferibilidade de camadas; o dataset Flowers102). Inclua a referência completa.
- **Como saber se deu certo:** a Pessoa B confirma que recebeu.
- **Se der errado:** se não conseguir acesso a um artigo, avise o grupo cedo.

#### Passo A.6. Fazer a busca de learning rate (tarefa de rodar)

A busca testa 3 valores de learning rate por técnica e dataset e grava o melhor.

- **O que fazer:** rodar a busca de `scratch`, `lp` e `stages_34`.
- **Onde:** células 1 a 6 (preparação), depois célula 8.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner A --autosave
  ```
  Cada resultado é enviado sozinho ao GitHub assim que termina (é isso que o `--autosave` faz).
- **Como saber se deu certo:** depois de cada execução aparece `[git] enviado ao GitHub.`. Para cada técnica e dataset aparecem `Melhor LR para lp/flowers102: ... (val_f1_macro=...)` e `Gravado em .../configs/lr/lp.yaml`. No GitHub existem `configs/lr/scratch.yaml`, `configs/lr/lp.yaml` e `configs/lr/stages_34.yaml`, cada um com uma linha para `bloodmnist` e outra para `flowers102`.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo: os valores já testados são pulados (`[pulando] ...`). Se aparecer `[git] AVISO: não foi possível enviar ao GitHub`, veja a seção Problemas comuns.

#### Passo A.7. Rodar o baseline inicial do `lp` no Flowers102 (tarefa de rodar)

- **O que fazer:** rodar 1 treino do `lp` no Flowers102 (seed 0) para o M3.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.run --dataset flowers102 --scenario k10 --technique lp --seed 0 --autosave
  ```
  Esse treino faz parte do plano: o lote do Passo A.8 vai pulá-lo.
- **Como saber se deu certo:** aparecem `[ok] train flowers102/k10/lp/seed0  val_f1=...  test_f1=...` e `[git] enviado ao GitHub.`. O arquivo `results/runs/flowers102/k10/lp/seed0.json` aparece no GitHub; o `test_f1_macro` dentro dele é o número do baseline.
- **Se der errado:** `Erro: Não há learning rate definido`: a busca do Passo A.6 ainda não terminou. Veja a seção Problemas comuns.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo A.8. Rodar todos os treinos (tarefa de rodar)

- **O que fazer:** rodar `scratch`, `lp` e `stages_34` em todos os cenários e seeds (54 treinos).
- **Onde:** células 1 a 6, depois célula 9.
- **Como:** na célula 9, escolha o dataset da vez e rode:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner A --dataset flowers102 --autosave
  ```
  Cada treino é enviado sozinho ao GitHub assim que termina. Antes de fechar o Colab, rode a célula 10 como garantia.
- **Como saber se deu certo:** `Pessoa A: N execuções no filtro, M a rodar.` no começo, `[ok] train ...` e `[git] enviado ao GitHub.` a cada treino e `Lote concluído.` no fim. A célula 11 mostra o progresso (`Pessoa A: x/72 concluídas`).
- **Se der errado:** desconexão no meio: rode de novo as células 1 a 6 e a 9. O que já terminou é pulado; só o treino interrompido recomeça. Outros erros: seção Problemas comuns.

#### Passo A.9. Analisar a H1 (tarefa de conferir e de escrever)

- **O que fazer:** comparar `lp` com `ft` em cada dataset (o `ft` é rodado pela Pessoa B).
- **Onde:** tabelas que a Pessoa D gera no M4: `results/tables/summary_stats.csv` (média e IC 95% por técnica) e `results/tables/wilcoxon.csv` (linha `lp` vs `ft` de cada dataset). Texto no documento compartilhado.
- **Como:** compare a média do F1 macro de `lp` e `ft` em cada cenário. No `wilcoxon.csv`, olhe `mean_diff` (positivo = `lp` melhor) e `p_holm` (p-valor corrigido). Escreva se a H1 se confirma: no Flowers102, `lp` próximo de `ft`; no BloodMNIST, `ft` claramente melhor.
- **Como saber se deu certo:** o texto cita números das tabelas, com o cenário e o p-valor.
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (ela as gera quando todos os treinos estiverem no GitHub).

#### Passo A.10. Preencher o `REPRODUCIBILITY.md` (tarefa de escrever)

- **O que fazer:** marcar os itens do checklist e completar as informações.
- **Onde:** `REPRODUCIBILITY.md`, editado no GitHub (lápis > Commit changes).
- **Como:** troque `- [ ]` por `- [x]` em cada item conferido. Para registrar as versões das bibliotecas, rode numa célula nova do Colab (depois das células 1 a 6):
  ```
  !pip freeze > experiments/pip_freeze_A.txt
  ```
  e depois a célula 10 (ela envia a pasta `experiments/`). Peça às outras pessoas que façam o mesmo com a própria letra. Registre o modelo de GPU que cada um usou (aparece na célula 2).
- **Como saber se deu certo:** todos os itens marcados, e os arquivos `experiments/pip_freeze_*.txt` aparecem no GitHub.
- **Se der errado:** item que não pode ser marcado: escreva ao lado o que falta e avise o grupo.

---

## 5B. Pessoa B (fine-tuning e âncora externa)

Técnicas: `ft` e `lpft`. Total: 36 treinos e 18 execuções da busca de learning rate.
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
- **Se der errado:** veja o Passo P.6 e a seção Problemas comuns.

#### Passo B.3. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner B --smoke
  ```
- **Como saber se deu certo:** linhas `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/` (não são enviados ao GitHub).
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo B.4. Fazer a busca de learning rate (tarefa de rodar)

A busca do `ft` testa 3 valores por dataset. A do `lpft` tem **duas etapas por dataset** e
não depende de ninguém: primeiro escolhe o `lp_lr` (learning rate da fase 1, em que só a
cabeça treina) com os valores `[1e-3, 1e-2, 1e-1]`; depois, com esse `lp_lr`, escolhe o
learning rate da fase 2 com `[1e-4, 1e-3, 1e-2]`. O número de épocas da fase 1
(`lpft.lp_epochs`) é fixo no `configs/default.yaml`.

- **O que fazer:** rodar a busca de `ft` e `lpft`.
- **Onde:** células 1 a 6, depois célula 8.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner B --autosave
  ```
  Cada resultado é enviado sozinho ao GitHub assim que termina.
- **Como saber se deu certo:**
  - Para o `ft`: `Melhor LR para ft/flowers102: ...` e `Gravado em .../configs/lr/ft.yaml` (e o mesmo para `bloodmnist`).
  - Para o `lpft`: primeiro `Melhor lp_lr para lpft/flowers102: ...`, depois `Melhor LR para lpft/flowers102: ...`, os dois seguidos de `Gravado em .../configs/lr/lpft.yaml` (e o mesmo para `bloodmnist`).
  - No GitHub, o `configs/lr/lpft.yaml` fica assim (com os valores escolhidos):
    ```yaml
    bloodmnist:
      lp_lr: 0.01
      lr: 0.001
    flowers102:
      lp_lr: 0.1
      lr: 0.0001
    ```
  - São 18 execuções: 6 do `ft` e 12 do `lpft` (célula 11: `busca de LR 18/18`).
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo; os valores já testados são pulados. Se aparecer `Aviso: o resultado com lr=... usou lp_lr=..., diferente do escolhido`, alguém refez a etapa 1 depois da etapa 2: avise o grupo antes de usar `--force`.

#### Passo B.5. Rodar o baseline inicial e comparar com o MedMNIST (tarefa de rodar e de conferir)

- **O que fazer:** rodar `ft` no BloodMNIST `frac100` com a seed 0 e comparar a acurácia com a ResNet-18 publicada no artigo do MedMNIST.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.run --dataset bloodmnist --scenario frac100 --technique ft --seed 0 --autosave
  ```
  Para ver o número, rode numa célula nova:
  ```
  !python -c "import json; r = json.load(open('results/runs/bloodmnist/frac100/ft/seed0.json')); print('test_acc =', r['test_acc'], ' test_f1_macro =', r['test_f1_macro'])"
  ```
  Esse treino faz parte do plano: o lote do Passo B.8 vai pulá-lo.
  No artigo do MedMNIST v2 (Yang et al., 2023, revista Scientific Data), procure a tabela de benchmarks, coluna BloodMNIST, métrica ACC, linhas "ResNet-18 (28)" e "ResNet-18 (224)". Anote o valor exato do artigo.
- **Como saber se deu certo:** aparece `[git] enviado ao GitHub.` e o `test_acc` do nosso JSON fica perto do valor publicado (que é alto, por volta de 0,95). Diferenças pequenas são esperadas: lá a rede é treinada do zero por mais épocas e, no MedMNIST v2, as imagens de 224 são ampliadas a partir de 28 x 28, enquanto nós usamos imagens nativas de 224 e pesos do ImageNet.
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
- **Onde:** células 1 a 6, depois célula 9.
- **Como:** na célula 9, escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner B --dataset flowers102 --autosave
  ```
  Os treinos do `lpft` leem os dois learning rates (`lp_lr` e `lr`) do `configs/lr/lpft.yaml`. O `bloodmnist/frac100` é o cenário mais demorado: deixe-o para sessões em que você possa acompanhar. Cada treino é enviado sozinho ao GitHub; antes de fechar o Colab, rode a célula 10 como garantia.
- **Como saber se deu certo:** `[ok] train ...` e `[git] enviado ao GitHub.` a cada treino e `Lote concluído.` no fim. A célula 11 mostra `Pessoa B: x/54 concluídas`.
- **Se der errado:** desconexão no meio: rode de novo as células 1 a 6 e a 9. O que já terminou é pulado. Outros erros: seção Problemas comuns.

#### Passo B.9. Analisar a H2 (tarefa de conferir e de escrever)

- **O que fazer:** comparar `lpft` com `ft`, inclusive o desvio padrão entre seeds.
- **Onde:** tabelas que a Pessoa D gera no M4: `results/tables/h2_std.csv` (desvio padrão de `lpft` e `ft` por cenário), `results/tables/summary_stats.csv` e `results/tables/wilcoxon.csv` (linha `lpft` vs `ft`); figura `figures/fig3_seed_std.png`.
- **Como:** a H2 se confirma se o `lpft` tem F1 igual ou maior que o `ft` **e** menor desvio padrão (no `h2_std.csv`, `std_ratio_lpft_ft` menor que 1), principalmente nos cenários com poucos dados.
- **Como saber se deu certo:** o texto cita os números por cenário e o p-valor corrigido (`p_holm`).
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (ela as gera quando todos os treinos estiverem no GitHub).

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
- **Se der errado:** veja o Passo P.6 e a seção Problemas comuns.

#### Passo C.4. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas e a seleção nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Para você, ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner C --smoke --include-selection
  ```
- **Como saber se deu certo:** linhas `[ok] seleção ...` e `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/` (não são enviados ao GitHub).
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo C.5. Conferir a seleção no BloodMNIST (tarefa de rodar e de conferir)

- **O que fazer:** rodar uma seleção de verdade no BloodMNIST e aprender a ler o resultado.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.select --dataset bloodmnist --scenario frac10 --seed 0 --variant warmup --autosave
  ```
  Para ver o arquivo gerado:
  ```
  !cat results/selection/bloodmnist/frac10/warmup/seed0.json
  ```
  Essa medição faz parte do plano e será pulada no lote.
- **Como saber se deu certo:** aparecem `[ok] seleção bloodmnist/frac10/warmup/seed0  ranking=[...]  escolhida=stages_..` e `[git] enviado ao GitHub.`. Como ler o JSON:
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
- **Onde:** células 1 a 6, depois célula 8.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner C --autosave
  ```
  A seleção automática não precisa de learning rate.
- **Como saber se deu certo:** `[git] enviado ao GitHub.` depois de cada execução, `Melhor LR para stages_12/flowers102: ...` e `Gravado em .../configs/lr/stages_12.yaml` (o mesmo para `stages_23` e `bloodmnist`). Os dois arquivos aparecem em `configs/lr/` no GitHub.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo; os valores já testados são pulados.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo C.8. Rodar a seleção e os treinos (tarefa de rodar)

- **O que fazer:** rodar as 36 medições da seleção (2 variantes x 18 pares) e os 36 treinos de `stages_12` e `stages_23`.
- **Onde:** células 1 a 6, depois célula 9 (ou uma célula nova, para rodar só a seleção).
- **Como:** se quiser adiantar só a seleção (ela é rápida e não precisa da busca de learning rate), rode numa célula nova:
  ```
  !python -m tlsel.cli.run_batch --owner C --only-selection --autosave
  ```
  Para o resto, na célula 9 escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  Para você, a célula executa (a seleção que faltar roda primeiro):
  ```
  !python -m tlsel.cli.run_batch --owner C --include-selection --dataset flowers102 --autosave
  ```
  Cada resultado é enviado sozinho ao GitHub; antes de fechar o Colab, rode a célula 10 como garantia.
- **Como saber se deu certo:** `[ok] seleção ...`, `[ok] train ...` e `[git] enviado ao GitHub.` a cada execução e `Lote concluído.` no fim. Com `--only-selection`, o começo mostra `Pessoa C: 36 execuções no filtro` (na primeira vez). A célula 11 mostra `Pessoa C: x/84 concluídas (busca de LR x/12; treinos x/36; seleção x/36)`.
- **Se der errado:** desconexão: rode de novo as mesmas células; o que terminou é pulado. Outros erros: seção Problemas comuns.

#### Passo C.9. Interpretar a P2 e a H3 (tarefa de conferir e de escrever)

- **O que fazer:** dizer se a seleção automática acerta a melhor combinação e se supera as referências.
- **Onde:** tabelas que a Pessoa D gera no M4: `results/tables/p2_summary.csv`, `results/tables/p2_per_seed.csv`, `results/tables/p2_stage_frequency.csv` e `results/tables/wilcoxon.csv` (linhas `auto_warmup` e `auto_random_head`); figuras `figures/fig4_selection_scores.png` e `figures/fig5_stage_combinations.png`.
- **Como:** no `p2_summary.csv`, para cada dataset, cenário e variante: `hit_rate` (fração de seeds em que a escolha foi a melhor das 6), `mean_rank` (1 é o melhor, 6 o pior), `mean_regret` (quanto de F1 se perdeu em relação à melhor). Compare `f1_selected` com `f1_stages_34`, `f1_stages_12` e `f1_random_expected` (a média das 6, isto é, uma escolha ao acaso). Compare `warmup` com `random_head` (a ablação).
- **Como saber se deu certo:** o texto responde à P2 com números e diz se a H3 se confirma.
- **Se der errado:** se as tabelas ainda não existem, peça à Pessoa D (ela as gera quando todos os treinos estiverem no GitHub). Avisos `medições ignoradas por falta de alguma das 6 combinações` indicam treinos `stages_*` faltando.

#### Passo C.10. Fazer a análise de erros (tarefa de rodar e de escrever)

- **O que fazer:** gerar as matrizes de confusão e o F1 por classe e comentar os erros.
- **Onde:** células 1 a 6 (depois que **todos** os treinos e seleções estiverem no GitHub), depois uma célula nova.
- **Como:**
  ```
  !python -m analysis.errors --results-root results --out figures
  ```
  Depois rode a célula 10, que envia `figures/` e `results/tables/`.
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
  - Protocolo: seeds (0 a 4; 0 a 2 no `frac100`), busca de learning rate (3 valores, seed 0, cenário com menos dados; no LP-FT, duas etapas), SGD com cosine, batch 64, early stopping com paciência 8 no F1 macro de validação, épocas máximas por cenário. Os valores estão no `configs/default.yaml`; as justificativas, no `DECISOES.md`.
- **Como saber se deu certo:** os números batem com o `configs/default.yaml` depois da Fase 0.
- **Se der errado:** se algo mudou na Fase 0, use o valor do `DECISOES.md`.

### Antes do M3 (até 05/11)

#### Passo D.2. Abrir o Colab e preparar a sessão (tarefa de rodar)

- **O que fazer:** abrir a sessão e deixar tudo pronto.
- **Onde:** a sua cópia de `notebooks/colab_runner.ipynb`, células 1 a 6.
- **Como:** ligue a GPU (**Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**). Confira `OWNER = "D"` na célula 1. Rode as células 1, 2, 3, 4, 5 e 6 em ordem.
- **Como saber se deu certo:** célula 2 mostra `GPU disponível`; célula 6 mostra `Git configurado para push.`
- **Se der errado:** veja o Passo P.6 e a seção Problemas comuns.

#### Passo D.3. Rodar o smoke test da sua parte (tarefa de rodar)

- **O que fazer:** testar suas técnicas nos dados reais, com 1 época (e baixar os datasets para o Drive, se ainda não estiverem lá).
- **Onde:** célula 7.
- **Como:** rode a célula 7. Ela executa:
  ```
  !python -m tlsel.cli.run_batch --owner D --smoke
  ```
- **Como saber se deu certo:** linhas `[ok] train ...` e, no fim, `Lote concluído.` Os resultados vão para `results_smoke/` (não são enviados ao GitHub).
- **Se der errado:** erro de download: rode de novo. Se persistir, apague a pasta `dl-projeto/data` do Drive e tente de novo.

#### Passo D.4. Gerar o plano de experimentos (tarefa de rodar)

- **O que fazer:** gerar a lista de todas as 282 execuções previstas.
- **Onde:** células 1 a 6 (a GPU não é necessária), depois uma célula nova.
- **Como:**
  ```
  !python -m tlsel.cli.plan
  ```
  Depois rode a célula 10, que envia a pasta `experiments/`.
- **Como saber se deu certo:** aparece `282 execuções gravadas em .../experiments/plan.csv: 180 treinos, 66 buscas de LR, 36 seleções. Concluídas: 0.` O arquivo `experiments/plan.csv` tem as colunas `owner, kind, dataset, scenario, technique, variant, seed, lr_value, status` (na busca de LR do `lpft`, `variant` vale `lp_lr` nas linhas da etapa 1).
- **Se der errado:** um número diferente de 282 indica que o `configs/default.yaml` ou o `configs/owners.yaml` mudou. Confira com o `DECISOES.md`.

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
- **Como saber se deu certo:** antes dos treinos aparece `Geral: 0/282 concluídas, 282 pendentes.` e, por pessoa, `Pessoa A: 0/72`, `Pessoa B: 0/54`, `Pessoa C: 0/84`, `Pessoa D: 0/72`.
- **Se der errado:** se os números de alguém não sobem, essa pessoa provavelmente está rodando sem `--autosave` e sem a célula 10, ou o envio dela está falhando (veja a seção Problemas comuns).

#### Passo D.6. Testar as análises com resultados fictícios (tarefa de rodar)

- **O que fazer:** confirmar que todas as análises funcionam antes dos resultados reais.
- **Onde:** células 1 a 6, depois uma célula nova.
- **Como:**
  ```
  !make analysis-fake
  ```
  Os resultados fictícios ficam em `results_fake/`, que nunca vai para o GitHub. **Nunca** use esses números no artigo.
- **Como saber se deu certo:** aparecem `282 arquivos de resultado fictícios gravados em results_fake`, tabelas impressas na tela e linhas `Figura: results_fake/figures/fig1_f1_vs_data.pdf / .png` até `fig5`, além das 4 figuras `errors_cm_*`. Para ver uma figura, rode numa célula nova:
  ```python
  from IPython.display import Image
  Image("results_fake/figures/fig1_f1_vs_data.png")
  ```
- **Se der errado:** copie o erro e mande no grupo.

#### Passo D.7. Escrever parágrafos de trabalhos relacionados (tarefa de escrever)

- **O que fazer:** escrever um parágrafo para Raghu et al. (2019), Yang et al. (2023) e Acevedo et al. (2020).
- **Onde:** no documento compartilhado do grupo, e avisar a Pessoa B até **04/11 de manhã**.
- **Como:** o que cada artigo fez, o resultado principal e a ligação com o nosso trabalho (transferência para imagens médicas; o MedMNIST; o dataset de células sanguíneas). Inclua a referência completa.
- **Como saber se deu certo:** a Pessoa B confirma que recebeu.
- **Se der errado:** se não conseguir acesso a um artigo, avise o grupo cedo.

#### Passo D.8. Fazer a busca de learning rate (tarefa de rodar)

- **O que fazer:** rodar a busca de `stages_13`, `stages_14` e `stages_24`.
- **Onde:** células 1 a 6, depois célula 8.
- **Como:** a célula 8 executa:
  ```
  !python -m tlsel.cli.lr_search --owner D --autosave
  ```
- **Como saber se deu certo:** `[git] enviado ao GitHub.` depois de cada execução, `Melhor LR para stages_13/flowers102: ...` e `Gravado em .../configs/lr/stages_13.yaml` (o mesmo para as outras técnicas e para `bloodmnist`). Os três arquivos aparecem em `configs/lr/` no GitHub.
- **Se der errado:** se o Colab desconectar, rode as células 1 a 6 e a 8 de novo; os valores já testados são pulados.

### Antes do M4 (até 15/11 para os treinos, 19/11 para a entrega)

#### Passo D.9. Rodar todos os treinos (tarefa de rodar)

- **O que fazer:** rodar `stages_13`, `stages_14` e `stages_24` em todos os cenários e seeds (54 treinos).
- **Onde:** células 1 a 6, depois célula 9.
- **Como:** na célula 9, escolha o dataset da vez:
  ```python
  DATASET_FILTER = "--dataset flowers102"  # na próxima sessão: "--dataset bloodmnist"
  ```
  O comando executado é:
  ```
  !python -m tlsel.cli.run_batch --owner D --dataset flowers102 --autosave
  ```
  Cada treino é enviado sozinho ao GitHub; antes de fechar o Colab, rode a célula 10 como garantia.
- **Como saber se deu certo:** `[ok] train ...` e `[git] enviado ao GitHub.` a cada treino e `Lote concluído.` no fim. A célula 11 mostra `Pessoa D: x/72 concluídas`.
- **Se der errado:** desconexão: rode de novo as células 1 a 6 e a 9; o que terminou é pulado. Outros erros: seção Problemas comuns.

#### Passo D.10. Gerar tabelas, testes estatísticos, métricas da P2 e gráficos (tarefa de rodar)

- **O que fazer:** quando **todos** os resultados estiverem no GitHub (15/11), gerar todas as análises e compartilhar.
- **Onde:** células 1 a 6 (a célula 4 traz os resultados de todos), depois uma célula nova.
- **Como:** primeiro confira que nada falta:
  ```
  !python -m tlsel.cli.status --max-list 0
  ```
  Depois gere tudo:
  ```
  !make analysis
  ```
  e rode a célula 10, que envia `results/`, `results/tables/` e `figures/`.
- **Como saber se deu certo:** o status mostra `Geral: 282/282 concluídas`. O `make analysis` mostra `180 treinos em results/summary.csv`, `Completude: 282/282 execuções do plano concluídas.`, as tabelas na tela e as linhas `Figura: ...`. Ficam no GitHub: `results/summary.csv`, `results/completeness.csv`, `results/tables/` (`summary_stats.csv` e `.tex`, `wilcoxon.csv` e `.tex`, `h2_std.csv`, `p2_summary.csv` e `.tex`, `p2_per_seed.csv`, `p2_stage_frequency.csv`, `errors_*.csv`) e `figures/` (`fig1` a `fig5` e `errors_cm_*`, em PDF e PNG). Os arquivos `.tex` estão prontos para o artigo.
- **Se der errado:** se faltar algo, o `make analysis` ainda roda, mas com avisos (`Aviso: ...`). Veja no `results/completeness.csv` as linhas com `pending` e cobre os responsáveis. Para mostrar ao grupo, mande o link da pasta `figures/` e de `results/tables/` no GitHub.

---

## 6. Rotina de cada sessão no Colab

Faça isto **toda vez** que for rodar experimentos.

1. **Abrir:** abra a **sua cópia** de `colab_runner.ipynb` no Drive (Passo P.3).
2. **Ligar a GPU:** **Ambiente de execução** > **Alterar o tipo de ambiente de execução** > **GPU T4**.
3. **Conferir a sua letra:** na célula 1, `OWNER = "A"` (no exemplo, Pessoa A; use a sua letra: A, B, C ou D).
4. **Rodar as células 1 a 6, em ordem.** A célula 4 traz do GitHub tudo o que os outros enviaram.
5. **Rodar o trabalho do dia:** célula 8 (busca de learning rate, se ainda não terminou) e/ou célula 9 (treinos). A célula "Fase 0" e a célula 7 (smoke) só precisam ser rodadas na primeira sessão ou depois de mudanças no código.
6. **O resultado é enviado sozinho.** Nas células 8 e 9, ao fim de **cada** execução aparece `[git] enviado ao GitHub.`: aquele resultado já está salvo no repositório e não se perde mais, mesmo que o Colab desconecte logo depois.
7. **Antes de fechar, rode a célula 10** (salvar o progresso), como garantia extra. Ela envia qualquer coisa que tenha ficado para trás, inclusive arquivos gerados à mão (`figures/`, `experiments/`, `results/tables/`). Se aparecer `Nada novo para commitar.`, está tudo certo.
8. **Conferir:** rode a célula 11 para ver o que falta.

**Se o Colab desconectar no meio:** abra de novo, refaça os itens 2 a 4 e rode de novo a mesma
célula (8 ou 9). **O que já terminou é pulado** (aparece `[pulando] ...: já concluída`). Só a
execução que estava no meio recomeça do zero, porque o resultado só é gravado no fim.

**Se o envio automático falhar** (por exemplo, internet instável ou token vencido): aparece um
aviso começando com `[git] AVISO: não foi possível enviar ao GitHub`, mas o lote **continua**.
Uma cópia do resultado vai para a pasta `dl-projeto/backup` do seu Drive, e o envio é tentado
de novo ao fim da próxima execução. Se a sessão cair antes disso, na próxima sessão as células
8 e 9 recuperam sozinhas os arquivos do backup e os enviam (aparece
`[git] N arquivo(s) recuperado(s) do backup`). Não apague a pasta `backup`.

---

## 7. Rodar localmente na sua GPU (opcional)

Se você tem um computador com **placa de vídeo NVIDIA**, pode rodar os seus experimentos nele
em vez do Colab. Os resultados são os mesmos arquivos, enviados ao mesmo repositório. Pode
até alternar: um dia no Colab, outro no computador, porque o que já terminou é sempre pulado.
Sem placa NVIDIA (por exemplo, em um Mac), use o Colab.

Os comandos abaixo são para o **PowerShell do Windows** e rodam no **terminal do computador**,
dentro da pasta do repositório. No Linux, troque `C:\venvs\dl\Scripts\Activate.ps1` por
`source ~/venvs/dl/bin/activate`, os caminhos `C:\...` por pastas da sua casa (por exemplo,
`~/dl-data`) e `$env:NOME = "valor"` por `export NOME=valor`.

### Passo L.1. Clonar o repositório (uma vez só)

- **O que fazer:** baixar o repositório para o seu computador.
- **Onde:** terminal do computador, numa pasta **fora do OneDrive, Google Drive ou Dropbox** (eles tentam sincronizar milhares de arquivos e atrapalham o git).
- **Como:** instale o Git (https://git-scm.com) se ainda não tiver e rode:
  ```powershell
  git clone https://github.com/stefany-cn/DL_final_project.git C:\projetos\DL_final_project
  cd C:\projetos\DL_final_project
  git config user.name "Seu Nome"
  git config user.email "seu-email@exemplo.com"
  ```
- **Como saber se deu certo:** a pasta `C:\projetos\DL_final_project` tem `configs`, `notebooks`, `src` etc.
- **Se der errado:** o Git abre uma janela pedindo login no GitHub: entre com a sua conta (a mesma que aceitou o convite). Se aparecer `Repository not found`, o convite do Passo P.1 ainda não foi aceito.

### Passo L.2. Descobrir qual versão do PyTorch instalar (uma vez só)

- **O que fazer:** ver qual versão de CUDA o driver da sua placa aceita.
- **Onde:** terminal do computador.
- **Como:**
  ```powershell
  nvidia-smi
  ```
- **Como saber se deu certo:** aparece uma tabela com o nome da placa e, no canto superior direito, `CUDA Version: XX.X`. Use essa versão para escolher o endereço do PyTorch no Passo L.3:

  | `CUDA Version` no `nvidia-smi` | Endereço (`--index-url`) |
  |---|---|
  | 13.0 ou maior | `https://download.pytorch.org/whl/cu130` |
  | 12.8 ou 12.9 | `https://download.pytorch.org/whl/cu128` |
  | 12.6 ou 12.7 | `https://download.pytorch.org/whl/cu126` |

  Placas da série RTX 50 (por exemplo, RTX 5070 Ti) precisam de `cu128` ou `cu130`.
- **Se der errado:** `nvidia-smi` não é reconhecido: o driver da NVIDIA não está instalado (baixe em https://www.nvidia.com/drivers) ou a placa não é NVIDIA. Se a `CUDA Version` for menor que 12.6, atualize o driver.

### Passo L.3. Criar o ambiente Python com PyTorch para GPU (uma vez só)

- **O que fazer:** criar um ambiente Python separado, com o PyTorch que usa a placa.
- **Onde:** terminal do computador, dentro de `C:\projetos\DL_final_project`. O ambiente fica em `C:\venvs\dl`, **fora** de pastas sincronizadas.
- **Como:** é preciso ter o Python 3.10 ou mais novo (https://www.python.org). Rode, trocando o endereço do PyTorch pelo do Passo L.2:
  ```powershell
  python -m venv C:\venvs\dl
  C:\venvs\dl\Scripts\Activate.ps1
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
  python -m pip install -r requirements.txt
  python -m pip install -e .
  python -m pip install ipykernel
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```
- **Como saber se deu certo:** a última linha mostra a versão com `+cu...`, depois `True` e o nome da sua placa (por exemplo, `2.14.1+cu130 True NVIDIA GeForce RTX 5070 Ti`).
- **Se der errado:**
  - `Activate.ps1 não pode ser carregado porque a execução de scripts foi desabilitada`: rode uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, confirme e tente de novo.
  - Aparece `False` ou `+cpu`: o PyTorch de CPU foi instalado. Rode `python -m pip uninstall -y torch torchvision` e repita a linha do `--index-url`.
  - Aparece `no kernel image is available for execution on the device`: o PyTorch é antigo demais para a placa. Use o endereço `cu128` ou `cu130`.

### Passo L.4. Abrir o terminal de cada sessão

- **O que fazer:** ativar o ambiente e dizer onde ficam os dados e o backup.
- **Onde:** terminal do computador, dentro de `C:\projetos\DL_final_project`.
- **Como:** faça isto **sempre** que abrir um terminal novo:
  ```powershell
  C:\venvs\dl\Scripts\Activate.ps1
  $env:DATA_ROOT = "C:\dl-data"
  $env:BACKUP_ROOT = "C:\dl-backup"
  git pull --rebase --autostash
  ```
  `DATA_ROOT` é onde os datasets são baixados (alguns GB; fora de pastas sincronizadas). `BACKUP_ROOT` é a pasta de cópia de segurança do envio automático. Para não precisar repetir as duas variáveis, grave-as uma vez com `setx DATA_ROOT C:\dl-data` e `setx BACKUP_ROOT C:\dl-backup` e abra um terminal novo.
- **Como saber se deu certo:** o começo da linha do terminal mostra `(dl)` e o `git pull` termina sem erro (`Already up to date.` ou a lista do que chegou).
- **Se der errado:** se o `git pull` pedir login, entre com a sua conta do GitHub na janela que abrir.

### Passo L.5. Testar a instalação (uma vez só, e na Fase 0)

- **O que fazer:** rodar os testes automáticos e o smoke test sintético. O `make` costuma não existir no Windows, então use os comandos Python equivalentes.
- **Onde:** terminal do computador, depois do Passo L.4.
- **Como:**
  ```powershell
  python -m pytest
  python -m tlsel.cli.smoke --device cpu
  python -m tlsel.cli.run_batch --owner A --smoke
  ```
  A última linha é o smoke com os dados reais (no exemplo, Pessoa A; use a sua letra: A, B, C ou D): na primeira vez, ela baixa os datasets para `C:\dl-data` e os pesos do ImageNet.
- **Como saber se deu certo:** `67 passed`; depois `Smoke concluído em ...s; 21 arquivos JSON verificados`; e, no smoke real, linhas `[ok] ...` e `Lote concluído.`
- **Se der errado:** erro de download: rode de novo. Copie qualquer `failed` e mande no grupo.

### Passo L.6. Rodar os seus experimentos

- **O que fazer:** usar os mesmos comandos das células do Colab, sem o `!` e com `--autosave`.
- **Onde:** terminal do computador, depois do Passo L.4.
- **Como:** os comandos da sua parte estão na tabela "Seus comandos no computador", logo abaixo. Com `--autosave`, cada resultado é enviado ao GitHub assim que termina, com o login do Git do seu computador (não é preciso token). Diferenças em relação ao Colab:
  - Não há desconexão: pode rodar o lote inteiro de uma vez, sem `--dataset`.
  - **Desative a suspensão do computador** durante os treinos (Configurações > Sistema > Energia). Se ele suspender, o treino em andamento recomeça do zero (os concluídos continuam salvos).
  - Notebooks (`00_data_check.ipynb`, `01_analysis.ipynb`): abra no VS Code, escolha o kernel `C:\venvs\dl` e rode tudo. Fora do Colab, a célula "Preparação" só ajusta a pasta de trabalho.
  - Não existe "célula 10": se gerar arquivos à mão (figuras, tabelas, `pip freeze`), envie-os com `git add`, `git commit` e `git push` (veja a tabela).
- **Como saber se deu certo:** as mesmas mensagens do Colab: `[ok] ...`, `[git] enviado ao GitHub.` e `Lote concluído.`
- **Se der errado:**
  - Ficou muito lento ou a memória (RAM) acabou no BloodMNIST: no Windows, cada worker do carregamento de dados recebe uma cópia do dataset inteiro. Acrescente `--num-workers 0` ao comando. Isso só muda a sequência aleatória do augmentation; avise o grupo e registre no `DECISOES.md`.
  - `[git] AVISO: não foi possível enviar ao GitHub`: confira a internet e o login do Git (rode `git push` sozinho para ver o erro). A cópia fica em `C:\dl-backup` e é enviada na próxima execução com `--autosave`.
  - Outros erros: veja a seção Problemas comuns (os conselhos sobre o Colab valem para o terminal sem o `!`).

### Seus comandos no computador: Pessoa A

| Passo do guia | Comando no terminal do computador |
|---|---|
| A.4 Verificação dos dados | Abra `notebooks/00_data_check.ipynb` no VS Code (kernel `C:\venvs\dl`) e rode tudo |
| A.6 Busca de learning rate | `python -m tlsel.cli.lr_search --owner A --autosave` |
| A.7 Baseline do `lp` | `python -m tlsel.cli.run --dataset flowers102 --scenario k10 --technique lp --seed 0 --autosave` |
| A.8 Todos os treinos | `python -m tlsel.cli.run_batch --owner A --autosave` |
| A.10 Versões das bibliotecas | `python -m pip freeze > experiments/pip_freeze_A.txt`, depois `git add experiments/pip_freeze_A.txt`, `git commit -m "versões: pessoa A"` e `git push` |
| Progresso | `python -m tlsel.cli.status --owner A` |

### Seus comandos no computador: Pessoa B

| Passo do guia | Comando no terminal do computador |
|---|---|
| B.4 Busca de learning rate (`ft` e as duas etapas do `lpft`) | `python -m tlsel.cli.lr_search --owner B --autosave` |
| B.5 Baseline do `ft` | `python -m tlsel.cli.run --dataset bloodmnist --scenario frac100 --technique ft --seed 0 --autosave` |
| B.5 Ver a acurácia | `python -c "import json; r = json.load(open('results/runs/bloodmnist/frac100/ft/seed0.json')); print('test_acc =', r['test_acc'], ' test_f1_macro =', r['test_f1_macro'])"` |
| B.8 Todos os treinos | `python -m tlsel.cli.run_batch --owner B --autosave` |
| Versões das bibliotecas (para o `REPRODUCIBILITY.md`) | `python -m pip freeze > experiments/pip_freeze_B.txt`, depois `git add experiments/pip_freeze_B.txt`, `git commit -m "versões: pessoa B"` e `git push` |
| Progresso | `python -m tlsel.cli.status --owner B` |

### Seus comandos no computador: Pessoa C

| Passo do guia | Comando no terminal do computador |
|---|---|
| C.5 Conferir a seleção | `python -m tlsel.cli.select --dataset bloodmnist --scenario frac10 --seed 0 --variant warmup --autosave` e depois `type results\selection\bloodmnist\frac10\warmup\seed0.json` (no Linux, `cat`) |
| C.7 Busca de learning rate | `python -m tlsel.cli.lr_search --owner C --autosave` |
| C.8 Só a seleção | `python -m tlsel.cli.run_batch --owner C --only-selection --autosave` |
| C.8 Seleção e treinos | `python -m tlsel.cli.run_batch --owner C --include-selection --autosave` |
| C.10 Análise de erros | `python -m analysis.errors --results-root results --out figures`, depois `git add figures/ results/tables/`, `git commit -m "análise de erros"` e `git push` |
| Versões das bibliotecas (para o `REPRODUCIBILITY.md`) | `python -m pip freeze > experiments/pip_freeze_C.txt`, depois `git add experiments/pip_freeze_C.txt`, `git commit -m "versões: pessoa C"` e `git push` |
| Progresso | `python -m tlsel.cli.status --owner C` |

### Seus comandos no computador: Pessoa D

| Passo do guia | Comando no terminal do computador |
|---|---|
| D.4 Plano de experimentos | `python -m tlsel.cli.plan`, depois `git add experiments/plan.csv`, `git commit -m "plano de experimentos"` e `git push` |
| D.5 Status | `python -m tlsel.cli.status` (todas as pessoas) ou `python -m tlsel.cli.status --owner A --max-list -1` |
| D.6 Análises com dados fictícios | `python -m analysis.make_fake_results --out results_fake` e depois os cinco comandos da linha D.10 trocando `results` por `results_fake` e `--out figures` por `--out results_fake/figures` |
| D.8 Busca de learning rate | `python -m tlsel.cli.lr_search --owner D --autosave` |
| D.9 Todos os treinos | `python -m tlsel.cli.run_batch --owner D --autosave` |
| D.10 Análises reais (o `make analysis` sem `make`) | `python -m analysis.aggregate --results-root results`, `python -m analysis.stats --results-root results`, `python -m analysis.p2_metrics --results-root results`, `python -m analysis.plots --results-root results --out figures` e `python -m analysis.errors --results-root results --out figures`; depois `git add results/ figures/`, `git commit -m "tabelas e figuras"` e `git push` |
| Versões das bibliotecas (para o `REPRODUCIBILITY.md`) | `python -m pip freeze > experiments/pip_freeze_D.txt`, depois `git add experiments/pip_freeze_D.txt`, `git commit -m "versões: pessoa D"` e `git push` |

---

## 8. Problemas comuns

### O Colab desconectou

- **O que fazer:** abra o notebook de novo, ligue a GPU, rode as células 1 a 6 e depois a mesma célula que estava rodando (8 ou 9).
- **Como saber se deu certo:** aparecem linhas `[pulando] ...: já concluída` para tudo o que já tinha terminado. Como cada resultado é enviado sozinho ao fim da execução, nada do que terminou se perde.
- **Se der errado:** se algo que tinha terminado recomeçar do zero, o envio daquela execução falhou e a cópia do backup não foi encontrada. Confira se a pasta `dl-projeto/backup` existe no Drive e avise o grupo.

### Acabou a cota de GPU

- **O que fazer:** o Colab gratuito limita o uso de GPU por dia. Espere o limite renovar (em geral, no dia seguinte) e continue de onde parou.
- **Alternativa:** outra pessoa do grupo com cota disponível pode rodar a sua parte. Os resultados são gravados pela técnica, não pela conta. Por exemplo, a Pessoa D pode rodar parte do lote da Pessoa A numa célula nova:
  ```
  !python -m tlsel.cli.run_batch --owner A --dataset bloodmnist --autosave
  ```
  Combinem antes no grupo **quem roda o quê**, para duas pessoas não rodarem o mesmo treino.
- **Não faça:** treinos principais em CPU (ficam lentos demais).

### Erro de push ou conflito no git

- **Aviso do envio automático** (`[git] AVISO: não foi possível enviar ao GitHub (...)`): o lote continua sozinho, a cópia vai para o backup e o envio é tentado de novo na próxima execução. Se o aviso se repetir em todas as execuções, o problema é o token: veja o item abaixo.
- `Authentication failed`, `403` ou `could not read Username`: o token expirou, foi apagado ou não tem permissão de escrita (no token clássico, falta o escopo `repo`; ou o convite do Passo P.1 não foi aceito). Gere outro (Passo P.2a ou P.2b), atualize o secret (Passo P.4) e rode a célula 6 de novo. As próximas execuções enviam também o que ficou pendente.
- `! [rejected] ... (fetch first)` na célula 10: alguém enviou algo antes de você. Rode a célula 10 de novo (ela faz `git pull --rebase` antes do push).
- `CONFLICT` ou "rebase in progress": não deveria acontecer, porque cada execução grava um arquivo diferente. Não tente resolver sozinho; numa célula nova rode `!git status`, copie a saída e mande no grupo. Seus resultados continuam no disco do Colab e no backup do Drive.

### Erro dizendo que falta o arquivo de learning rate

A mensagem é parecida com:
```
Erro: Não há learning rate definido para a técnica 'ft' no dataset 'bloodmnist' (.../configs/lr/ft.yaml). Rode antes a busca de LR:
  python -m tlsel.cli.lr_search --technique ft --dataset bloodmnist
```
No `lpft`, ela pode falar em `lp_lr (LR da fase 1)`.
- **Por quê:** os treinos usam o learning rate escolhido pela busca, gravado em `configs/lr/<tecnica>.yaml`.
- **O que fazer:** se a busca ainda não foi feita, rode a célula 8. Se já foi feita em outra sessão ou por outra pessoa, rode a célula 4 (para trazer o arquivo do GitHub). No `lpft`, se o erro fala em `lp_lr`, a busca parou entre as duas etapas: rode a célula 8 de novo.

### Resultado muito ruim ou estranho

- **O que conferir:** abra o JSON da execução (`results/runs/<dataset>/<cenario>/<tecnica>/seed<k>.json`, por exemplo com `!cat` numa célula) e olhe `lr`, `epochs_run`, `best_epoch`, `val_f1_macro` e `test_f1_macro`.
- **Sinais de problema:** F1 perto de 1 dividido pelo número de classes (por exemplo, perto de 0,01 no Flowers102 ou 0,12 no BloodMNIST), que é o nível de um chute; `best_epoch` igual a 1; ou valores muito diferentes entre seeds de um mesmo cenário.
- **Esperado:** o `scratch` (treino do zero) é bem pior que as outras técnicas, principalmente no Flowers102. Isso não é erro.
- **O que fazer:** **não apague** o arquivo e não use `--force` por conta própria. Avise o grupo com o caminho do JSON. Se o grupo decidir refazer, registre no `DECISOES.md`.

### Aparece "CUDA out of memory"

- **O que fazer:** **Ambiente de execução** > **Reiniciar sessão**, depois rode as células 1 a 6 e a célula que deu erro. Confira em **Ambiente de execução** > **Gerenciar sessões** se não há outro notebook seu usando a GPU e encerre-o.
- **Se persistir:** avise o grupo. Diminuir o `training.batch_size` no `configs/default.yaml` muda o protocolo para todos e precisa de decisão do grupo e registro no `DECISOES.md`.

---

## 9. Checklists por marco

### Pessoa A

- **M2 (01/11):**
  - [ ] Seção "Dados" no documento do grupo
  - [ ] Preparação concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Notebook `00_data_check.ipynb` rodado, sem `AssertionError`, e comentado no grupo
  - [ ] Parágrafos de He et al. (2016), Yosinski et al. (2014) e Nilsback e Zisserman (2008) enviados à Pessoa B (04/11)
  - [ ] `configs/lr/scratch.yaml`, `configs/lr/lp.yaml` e `configs/lr/stages_34.yaml` no GitHub
  - [ ] `results/runs/flowers102/k10/lp/seed0.json` no GitHub
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa A: 72/72 concluídas` (até 15/11)
  - [ ] Análise da H1 escrita
  - [ ] `REPRODUCIBILITY.md` preenchido e `experiments/pip_freeze_*.txt` no GitHub

### Pessoa B

- **M2 (01/11):**
  - [ ] Seção "Baseline" no documento do grupo
  - [ ] Preparação concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafos de Kornblith et al. (2019) e Kumar et al. (2022) escritos
  - [ ] Síntese única de trabalhos relacionados pronta
  - [ ] `configs/lr/ft.yaml` e `configs/lr/lpft.yaml` (com `lp_lr` e `lr` nos dois datasets) no GitHub
  - [ ] `results/runs/bloodmnist/frac100/ft/seed0.json` no GitHub e comparado com o MedMNIST
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa B: 54/54 concluídas` (até 15/11)
  - [ ] Análise da H2 escrita
  - [ ] Comparação com a âncora externa escrita

### Pessoa C

- **M2 (01/11 a 03/11):**
  - [ ] Seção "Questão e objetivo" no documento do grupo (01/11)
  - [ ] Proposta consolidada enviada para revisão (02/11)
  - [ ] Preparação concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafo de Lee et al. (2023) enviado à Pessoa B (04/11)
  - [ ] `results/selection/bloodmnist/frac10/warmup/seed0.json` no GitHub e explicado ao grupo
  - [ ] `configs/lr/stages_12.yaml` e `configs/lr/stages_23.yaml` no GitHub
- **M4 (15/11 e 19/11):**
  - [ ] Célula 11: `Pessoa C: 84/84 concluídas` (até 15/11)
  - [ ] Interpretação da P2 e da H3 escrita
  - [ ] Figuras `errors_cm_*` e tabelas `errors_*.csv` geradas, enviadas e comentadas

### Pessoa D

- **M2 (01/11):**
  - [ ] Seções "Métricas" e "Protocolo experimental" no documento do grupo
  - [ ] Preparação concluída: célula 6 mostra `Git configurado para push.`
- **M3 (05/11):**
  - [ ] Parágrafos de Raghu et al. (2019), Yang et al. (2023) e Acevedo et al. (2020) enviados à Pessoa B (04/11)
  - [ ] `experiments/plan.csv` no GitHub (282 execuções) e status explicado ao grupo
  - [ ] `make analysis-fake` rodado sem erro
  - [ ] `configs/lr/stages_13.yaml`, `configs/lr/stages_14.yaml` e `configs/lr/stages_24.yaml` no GitHub
- **M4 (15/11 a 19/11):**
  - [ ] Célula 11: `Pessoa D: 72/72 concluídas` (até 15/11)
  - [ ] `Geral: 282/282 concluídas` antes de gerar as análises
  - [ ] `make analysis` rodado e `results/tables/` e `figures/` no GitHub (16 e 17/11)

---

## 10. Glossário

- **Repositório:** a pasta do projeto guardada no GitHub, com todo o histórico de mudanças.
- **Commit:** um "ponto de salvamento" no histórico do repositório, com uma mensagem dizendo o que mudou.
- **Push:** enviar os seus commits do Colab (ou do computador) para o GitHub.
- **Pull:** trazer do GitHub os commits que os outros enviaram.
- **Token:** uma "senha" gerada no GitHub para programas (aqui, o Colab) enviarem arquivos em seu nome. O token fine-grained vale só para os repositórios escolhidos; o clássico vale para todos os repositórios da sua conta.
- **Backup:** cópia de segurança. Aqui, a pasta `dl-projeto/backup` do Drive, que guarda os resultados que não puderam ser enviados ao GitHub na hora.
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

## 11. Pendências do repositório

Itens pedidos no `BRIEF_REPOSITORIO.md` (ou necessários para este guia) que ainda não estão
implementados ou não foram testados:

1. **Datasets reais nunca rodados.** O `make smoke-real` e os carregadores do Flowers102 e do BloodMNIST não foram executados (exigem download). O primeiro teste real é o smoke da célula 7 no Colab.
2. **Caminho em GPU não testado.** A precisão mista e o uso de CUDA só foram testados em CPU.
3. **Envio automático testado só com repositórios locais.** Os testes automáticos cobrem commit, push, `pull --rebase` com trabalho de outra pessoa, falha de envio, backup e recuperação, mas usando um "GitHub" local. O primeiro envio real ao GitHub, com o token do Colab, acontece na primeira execução com `--autosave`.
4. **Notebooks não executados no Colab.** O `colab_runner.ipynb` e o `01_analysis.ipynb` dependem do Colab; o `00_data_check.ipynb` foi testado fora do Colab só com o dataset `fake`. A célula de preparação dos notebooks `00` e `01` também só roda de verdade no Colab.
5. **Tokens clássicos para as colaboradoras.** Como o repositório fica na conta pessoal `stefany-cn`, as outras três pessoas usam token clássico com o escopo `repo` (Passo P.2b), que dá acesso a todos os repositórios delas. É preciso apagar esses tokens no fim do projeto (Passo P.7).
6. **Link do artigo** no `README.md` ainda é um marcador (`ADICIONAR_LINK_DO_ARTIGO`).
7. **Comparação com a âncora externa do MedMNIST é manual.** Não há script que leia o valor publicado; a Pessoa B compara à mão (Passos B.5 e B.10).
8. **Versões das bibliotecas do Colab não são gravadas automaticamente.** Os JSON gravam só as versões do `torch` e do `torchvision`; o `pip freeze` é manual (Passo A.10).
9. **A tag `v1-protocolo` ainda não existe.** Ela é criada no fim da Fase 0 (Passo 0.4).
