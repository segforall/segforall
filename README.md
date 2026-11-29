<p align="center">
  <img src="assets/header.jpg" alt="SegForAll: AI plugin for medical image segmentation" width="100%">
</p>

<p align="center"><a href="#english">English</a> · <a href="#português-brasil">Português (Brasil)</a></p>

---

## English

### What is SegForAll?

Outlining structures by hand on CT scans and radiographs takes a long time. AI models can learn to do it, but training one usually calls for a powerful computer and programming skills.

SegForAll is a **plugin for Claude Code** (an AI assistant made by Anthropic). It guides you from *"I have a set of images and a goal"* to a trained segmentation model, using [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (a free, open-source tool that configures itself for each dataset) on Google Colab (a computer in the cloud that you use through the browser).

### How it helps health researchers

You talk to the assistant in plain language, in your own language. It does the technical work, and **you make the decisions**. With the plugin, it:

1. asks how much you already know and adjusts its explanations;
2. helps you define the goal and, before training, the success criteria;
3. checks your files for patient identification before anything is uploaded;
4. converts common formats to the layout nnU-Net expects;
5. inspects your dataset for problems such as duplicated images and masks that do not match their images, and builds a page for an expert to review suspicious annotations;
6. sets test images aside, to be evaluated only once;
7. prepares the Colab training notebook for your dataset;
8. tells you where an interrupted training stands and helps you solve errors;
9. runs the trained model on new images;
10. keeps a record of decisions and of AI use, and drafts a report for an article, which you complete.

You still need images that **have already been annotated** (the structures outlined) by someone qualified. The plugin does not annotate images for you.

### What it covers

- **Input formats for conversion:** one image file per case or one folder per DICOM series; masks as one file per case (including 3D Slicer `.seg.nrrd`), one binary mask per structure, or 2D images. DICOM SEG, RTSTRUCT and polygon files are **not supported**.
- **Annotation review:** points out suspicious cases and, after training, crosses them with the cross-validation results. An expert decides; the data are not changed.
- **Training notebook:** segmentation of labelled structures in 2D or 3D. For instances, keypoints or thin lines there is only the example notebook from the 2D radiograph experience, which needs adapting.
- **Evaluation:** Dice and HD95 for each structure, and a verdict against the criteria you confirmed before training.
- **Limited Colab budget:** optional early stopping, off by default.
- **Reporting errors:** when it meets a new error, the assistant may offer to report it as a **public** issue on this repository, under your GitHub account. It shows you the text first and sends it only if you say yes.

### What you will need

| Item | What it is for | Cost |
|---|---|---|
| [Claude Code](https://code.claude.com/docs/en/setup) and a Claude account | The assistant that runs the plugin | Paid plan or API credits |
| Google account with [Google Drive](https://drive.google.com) | Storing images, code and results | Free space is limited; larger datasets may need a paid plan |
| [Google Colab](https://colab.research.google.com) | The GPU that trains the model | A free tier exists, but plan on paid compute: training takes many hours |
| [Python 3](https://www.python.org/downloads/) on your computer | Checking your dataset locally | Free; the plugin asks before installing any package |
| Annotated images | The material the model learns from | Check the dataset license |

Check current prices and limits on each provider's website.

### How to install

1. Install Claude Code ([official instructions](https://code.claude.com/docs/en/setup)) and sign in.
2. Open Claude Code, type this command and press Enter:

```
/plugin marketplace add segforall/segforall
```

3. Then type:

```
/plugin install segforall@segforall
```

4. Restart Claude Code.

If you prefer your system terminal, use `claude plugin marketplace add segforall/segforall` and `claude plugin install segforall@segforall`.

### How to use

Open Claude Code in your project folder (where your images and annotations are). Type the command below, followed by your goal:

```
/segforall:train
```

Or copy this prompt and replace the parts in brackets:

```
Use the segforall:train skill. I want to train a model to segment [structure] on [type of image], for research.
My images are in the folder [folder] and the annotations in [folder].
The dataset comes from [source and license]. I have until [date] and I use Google Colab [free or paid plan].
Please guide me step by step.
```

If you do not know an answer, say so: the assistant will help you find out.

| Step | What the assistant does | What you do |
|---|---|---|
| 1. Your experience | Asks three short questions | Answer honestly; you can ask for more or less explanation at any time |
| 2. Goal | Asks about the structure, the data and the deadline | Confirm the success criteria **before** training |
| 3. Dataset | Inspects images and annotations and reports problems | Decide how to handle each one |
| 4. Test set | Sets test images aside | Do not change the list after training starts |
| 5. Notebook | Writes the Colab notebook and says which files to upload to Google Drive | Upload the files, open the notebook on Colab, choose a GPU and run the cells in order |
| 6. Training | Helps you read the logs and solve errors | Paste the error messages or share the log files |
| 7. Results and records | Summarizes results, decisions and AI use, and drafts a report | Check the images and numbers; write the interpretation yourself |
| 8. New images | Prepares the prediction notebook | Have an expert check the masks |

Other useful requests:

- *"Inspect my dataset before we do anything else."*
- *"My Colab session stopped during training. Here is the log. What should I do?"*
- *"Explain these results in plain words."*

If the session ends, reopen Claude Code in the same folder and ask it to continue from the project files (such as `OBJETIVO.md`, where your goal is recorded).

### Before you start

- **Research use only.** Not for diagnosis or any clinical decision.
- **Protect patient data.** Your images go to Google Drive and Colab, and what the assistant reads is sent to Anthropic. Remove patient identifiers (including those written inside files and on the images) and confirm that your ethics approval and your institution's rules allow it.
- **Early version (0.2.0).** The workflow came from two training experiences (3D CT and 2D radiographs) and has not yet been validated on a new dataset. The generic training and prediction notebooks **have not yet been run on Colab**, and format conversion has not been validated on real exports. The patient identification check does not prove that data are anonymized. Review each step and report problems in [Issues](https://github.com/segforall/segforall/issues), without attaching patient data.

### License and credits

Code under the [MIT license](LICENSE). Each dataset keeps its own license. If you publish results, cite your dataset and nnU-Net: Isensee F. et al., *Nature Methods* 18, 203–211 (2021), [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).

---

## Português (Brasil)

### O que é o SegForAll?

Contornar estruturas à mão em tomografias e radiografias leva muito tempo. Modelos de inteligência artificial podem aprender a fazer isso, mas treinar um modelo costuma exigir um computador potente e conhecimento de programação.

O SegForAll é um **plugin para o Claude Code** (um assistente de IA da Anthropic). Ele conduz você de *"tenho um conjunto de imagens e um objetivo"* até um modelo de segmentação treinado, usando o [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (ferramenta gratuita e aberta que se configura sozinha para cada conjunto de dados) no Google Colab (um computador na nuvem que você usa pelo navegador).

### Como ele ajuda pesquisadores da saúde

Você conversa com o assistente em linguagem comum, no seu idioma. Ele faz o trabalho técnico, e **as decisões são suas**. Com o plugin, ele:

1. pergunta o quanto você já sabe e ajusta as explicações;
2. ajuda a definir o objetivo e, antes do treino, os critérios de sucesso;
3. procura identificação de pacientes nos arquivos antes de qualquer envio;
4. converte formatos comuns para o layout que o nnU-Net espera;
5. inspeciona o seu conjunto de dados em busca de problemas, como imagens duplicadas e máscaras que não correspondem às imagens, e monta uma página para um especialista revisar anotações suspeitas;
6. separa imagens de teste, avaliadas uma única vez;
7. prepara o notebook de treino do Colab para o seu conjunto de dados;
8. informa em que ponto está um treino interrompido e ajuda a resolver erros;
9. roda o modelo treinado em imagens novas;
10. mantém um registro das decisões e do uso de IA e rascunha um relatório para artigo, que você completa.

Você ainda precisa de imagens **já anotadas** (com as estruturas contornadas) por alguém qualificado. O plugin não anota as imagens por você.

### O que ele cobre

- **Formatos aceitos na conversão:** um arquivo de imagem por caso ou uma pasta por série DICOM; máscaras em um arquivo por caso (inclusive `.seg.nrrd` do 3D Slicer), uma máscara binária por estrutura ou imagens 2D. DICOM SEG, RTSTRUCT e arquivos de polígonos **não são aceitos**.
- **Revisão de anotações:** aponta casos suspeitos e, depois do treino, cruza-os com os resultados da validação cruzada. Quem decide é um especialista; os dados não são alterados.
- **Notebook de treino:** segmentação de estruturas rotuladas em 2D ou 3D. Para instâncias, pontos-chave ou linhas finas há apenas o notebook de exemplo da experiência com radiografias 2D, que precisa ser adaptado.
- **Avaliação:** Dice e HD95 de cada estrutura e um veredito segundo os critérios que você confirmou antes do treino.
- **Orçamento limitado no Colab:** parada antecipada opcional, desligada por padrão.
- **Relato de erros:** diante de um erro novo, o assistente pode propor comunicá-lo como issue **pública** neste repositório, com a sua conta do GitHub. Ele mostra o texto antes e só envia se você disser sim.

### O que você vai precisar

| Item | Para que serve | Custo |
|---|---|---|
| [Claude Code](https://code.claude.com/docs/en/setup) e uma conta Claude | O assistente que executa o plugin | Plano pago ou créditos de API |
| Conta Google com [Google Drive](https://drive.google.com) | Guardar imagens, código e resultados | O espaço gratuito é limitado; conjuntos grandes podem exigir plano pago |
| [Google Colab](https://colab.research.google.com) | A GPU que treina o modelo | Há um plano gratuito, mas conte com computação paga: o treino leva muitas horas |
| [Python 3](https://www.python.org/downloads/) no seu computador | Conferir o conjunto de dados localmente | Gratuito; o plugin pergunta antes de instalar qualquer pacote |
| Imagens anotadas | O material com que o modelo aprende | Confira a licença do conjunto de dados |

Consulte os preços e limites atuais no site de cada serviço.

### Como instalar

1. Instale o Claude Code ([instruções oficiais](https://code.claude.com/docs/en/setup)) e entre na sua conta.
2. Abra o Claude Code, digite o comando abaixo e pressione Enter:

```
/plugin marketplace add segforall/segforall
```

3. Depois digite:

```
/plugin install segforall@segforall
```

4. Reinicie o Claude Code.

Se preferir o terminal do sistema, use `claude plugin marketplace add segforall/segforall` e `claude plugin install segforall@segforall`.

### Como usar

Abra o Claude Code na pasta do seu projeto (onde estão as imagens e as anotações). Digite o comando abaixo, seguido do seu objetivo:

```
/segforall:train
```

Ou copie este prompt e troque o que está entre colchetes:

```
Use a skill segforall:train. Quero treinar um modelo para segmentar [estrutura] em [tipo de imagem], para pesquisa.
Minhas imagens estão na pasta [pasta] e as anotações em [pasta].
O conjunto de dados vem de [origem e licença]. Tenho até [data] e uso o Google Colab [plano gratuito ou pago].
Conduza-me passo a passo, em português.
```

Se não souber responder algo, diga: o assistente ajuda a descobrir.

| Etapa | O que o assistente faz | O que você faz |
|---|---|---|
| 1. Sua experiência | Faz três perguntas curtas | Responda com sinceridade; pode pedir mais ou menos explicação a qualquer momento |
| 2. Objetivo | Pergunta sobre a estrutura, os dados e o prazo | Confirme os critérios de sucesso **antes** do treino |
| 3. Conjunto de dados | Inspeciona imagens e anotações e relata problemas | Decida o que fazer com cada um |
| 4. Teste | Separa as imagens de teste | Não mude a lista depois que o treino começar |
| 5. Notebook | Escreve o notebook do Colab e diz quais arquivos enviar ao Google Drive | Envie os arquivos, abra o notebook no Colab, escolha uma GPU e rode as células em ordem |
| 6. Treino | Ajuda a ler os registros e resolver erros | Cole as mensagens de erro ou compartilhe os arquivos de registro |
| 7. Resultados e registros | Resume resultados, decisões e uso de IA e rascunha um relatório | Confira as imagens e os números; escreva você a interpretação |
| 8. Imagens novas | Prepara o notebook de predição | Peça a um especialista que confira as máscaras |

Outros pedidos úteis:

- *"Inspecione meu conjunto de dados antes de qualquer outra coisa."*
- *"Minha sessão do Colab caiu durante o treino. Aqui está o registro. O que faço?"*
- *"Explique estes resultados em linguagem simples."*

Se a sessão terminar, reabra o Claude Code na mesma pasta e peça para continuar a partir dos arquivos do projeto (como o `OBJETIVO.md`, onde fica registrado o seu objetivo).

### Antes de começar

- **Somente para pesquisa.** Não serve para diagnóstico nem para decisão clínica.
- **Proteja os dados dos pacientes.** Suas imagens vão para o Google Drive e o Colab, e o que o assistente lê é enviado à Anthropic. Remova os identificadores dos pacientes (inclusive os gravados dentro dos arquivos e sobre as imagens) e confirme que a aprovação ética e as regras da sua instituição (e a LGPD) permitem esse uso.
- **Versão inicial (0.2.0).** O roteiro nasceu de duas experiências de treino (tomografia 3D e radiografias 2D) e ainda não foi validado em um conjunto de dados novo. Os notebooks genéricos de treino e de predição **ainda não foram executados no Colab**, e a conversão de formatos não foi validada com exportações reais. A checagem de identificação de pacientes não garante que os dados estejam anonimizados. Revise cada etapa e relate problemas em [Issues](https://github.com/segforall/segforall/issues), sem anexar dados de pacientes.

### Licença e créditos

Código sob [licença MIT](LICENSE). Cada conjunto de dados mantém a própria licença. Ao publicar resultados, cite o seu conjunto de dados e o nnU-Net: Isensee F. et al., *Nature Methods* 18, 203–211 (2021), [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).
