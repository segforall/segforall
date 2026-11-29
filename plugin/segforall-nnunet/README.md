# segforall

# English

A Claude Code plugin that guides a researcher from "I have a dataset and a goal" to a frozen-test, cross-validated nnU-Net segmentation training on Google Colab, with the notebook written for them. It carries the skill, the helper scripts, the notebook template, the custom trainers and a glossary.

**What it also does:** checks files for patient identification, converts common formats to the nnU-Net layout, builds a review page for suspicious annotations, reports where an interrupted training stands, runs the trained model on new cases, drafts a report for an article and, only with your explicit yes, reports a new error as a public GitHub issue. The generic training and prediction notebooks have **not yet been run on Colab**.

**Install**

```
/plugin marketplace add segforall/segforall
/plugin install segforall@segforall
```

Or in one step (Claude Code 2.1.275 or later): `/plugin install segforall@segforall --marketplace segforall/segforall`

**Requirements:** Python 3 on your computer. The skill checks it (`python -m v4_common.ambiente`) and asks before installing `numpy`, `scipy`, `SimpleITK` and `Pillow`. It never installs `nnunetv2` or `torch` locally; they run only on Colab.

**License:** MIT for the code. The datasets you train on have their own licenses.

# Português

Um plugin do Claude Code que conduz um pesquisador de "tenho um dataset e um objetivo" até um treino de segmentação com nnU-Net no Google Colab, com teste congelado e validação cruzada, com o notebook escrito para ele. Leva a skill, os scripts de apoio, o notebook-modelo, os trainers próprios e um glossário.

**O que ele também faz:** procura identificação de pacientes nos arquivos, converte formatos comuns para o layout do nnU-Net, monta uma página de revisão de anotações suspeitas, informa em que ponto está um treino interrompido, roda o modelo treinado em casos novos, rascunha um relatório para artigo e, só com o seu sim explícito, comunica um erro novo como issue pública no GitHub. Os notebooks genéricos de treino e de predição **ainda não foram executados no Colab**.

**Instalação**

```
/plugin marketplace add segforall/segforall
/plugin install segforall@segforall
```

Ou em um passo só (Claude Code 2.1.275 ou superior): `/plugin install segforall@segforall --marketplace segforall/segforall`

**Requisitos:** Python 3 no seu computador. A skill confere (`python -m v4_common.ambiente`) e pergunta antes de instalar `numpy`, `scipy`, `SimpleITK` e `Pillow`. Ela nunca instala `nnunetv2` nem `torch` localmente; eles rodam só no Colab.

**Licença:** MIT para o código. Os datasets em que você treina têm licenças próprias.
