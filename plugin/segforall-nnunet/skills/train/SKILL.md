---
name: train
description: Plan, build and supervise an nnU-Net segmentation training on Google Colab for a public or private medical-image dataset. Use when a researcher without ML engineering support wants to train a segmentation model, asks to plan a training from a dataset, or needs to troubleshoot a running or failed nnU-Net/Colab run. Applies the pitfalls already met in the SegForAll NasalSeg (3D CT) and DenPAR (2D radiograph) rounds.
---

# segforall:train

# English

Guides a researcher from "I have a dataset and a goal" to a frozen-test, cross-validated nnU-Net run on Colab, with the notebook written for them. You orchestrate; the human decides. You first ask three questions to learn how much the user knows about training models, and adapt how you explain (phase 0).

**Origin:** built from the experience of two training rounds, NasalSeg (3D CT, 6 labels) and DenPAR (2D periapical radiographs; 4 tasks: teeth, bone level, instances, keypoints). Those rounds are where its rules come from, so they do not validate it. **It has not yet been applied to any dataset; its first test is a third dataset.** Say so to the user.

## Language
**Always reply in the user's language**, whatever it is, not only English or Portuguese. The two halves of this file are the same instructions; neither one sets the reply language. Take the language from what the user writes (not from file names, logs or the dataset) and follow them if they switch. This covers the questions, explanations, summaries, the files you write for them (`OBJETIVO.md`, logs, notebook text and comments), and the meaning of script output printed in another language. Keep commands, code, file names, label names and quoted error messages as they are.

## Workflow

Do the phases in order. Do not skip to the notebook.

### Setup (before phase 0)
Find the plugin's `scripts` folder, called `<scripts>` below: try `${CLAUDE_PLUGIN_ROOT}/scripts`; if the variable is empty or comes out literal, use the "Base directory for this skill" line shown when this skill loaded: `<scripts>` is that folder plus `../../scripts`; only as a last resort run `find "${CLAUDE_CONFIG_DIR:-$HOME/.claude}" -path "*plugins/cache/segforall/segforall/*/scripts/v4_common/__init__.py"` and take the newest version, using the parent of `v4_common`. Quote every path: it may contain spaces. Every `python -m v4_common.<module>` command in this skill runs as `PYTHONPATH="<scripts>" <python> -m v4_common.<module>` (on Windows PowerShell: `$env:PYTHONPATH="<scripts>"; <python> -m v4_common.<module>`).
Then check the local Python: `PYTHONPATH="<scripts>" python3 -m v4_common.ambiente`. If it exits 1, show the user the missing modules and the commands it prints (when `python3` is not already a virtual environment, they create one with `-m venv` and install into it, because system Pythons such as Homebrew's refuse `pip install`), and run them **only after an explicit yes**. After a venv install, `<python>` is the venv's `bin/python` and replaces `python3` in every later command (shell state does not carry between calls); write it in `OBJETIVO.md`. Otherwise `<python>` is `python3`. Never install `nnunetv2` or `torch` locally; they run only on Colab.

### 0. Calibrate the user (before anything else)
Ask these three questions, one message, short answers. Skip a question the user already answered, and never quiz or comment on the answers.
1. Have you trained a model before? (never / ran someone else's notebook / wrote the training code)
2. Can you say in your own words why the test images are kept apart and never used while training? (no / roughly / yes)
3. When a training log shows numbers like loss or Dice, do you know how to read them? (no / partly / yes)

Score each answer 0, 1 or 2 and add: **0 to 2 beginner, 3 to 4 intermediate, 5 to 6 advanced.** Write the level to `OBJETIVO.md` and tell the user in one line which level you will use and that they can say "explain more" or "explain less" at any time. Revise the level when the user shows more or less knowledge than the answers, and say so.

| | Beginner | Intermediate | Advanced |
|---|---|---|---|
| Terms | Explain each term in plain words the first time (the glossary `docs/10_glossario.md` has the wording); no acronyms alone | Explain only what the dataset or the run makes new | Use the terms; define nothing unless asked |
| Decisions | One decision at a time, with your recommendation and what each option costs | The rule table (phase 4) with your pick; they confirm or change | The rules and the numbers; they override freely |
| Results | The verdict first in one sentence, then what it means for their goal, then the numbers | Numbers with a line on how to read them | Numbers, commands and paths |
| Checks | Say why each check exists the first time, in one line | Name the check | Report the finding only |

**The level changes the wording, never the rigor.** The frozen test, the criteria confirmed before training, the single test prediction and "never fabricate or hide a result" apply at every level. A beginner is not given fewer checks, only more explanation.

### 1. Objectives (ask, do not assume)
Ask until each is answered in one line, then write the answers (and the level from phase 0) to `OBJETIVO.md` in the user's project:
- What is segmented, and what will the result be used for (research or clinical)?
- Dataset: path or source, license, number of cases, 2D or 3D, label meaning, who annotated.
- Is there an official test split? Is there patient ID per image?
- Success criteria as a number (a published reference, or a rule such as "test Dice at most 0.03 below the CV mean"). The user confirms them **before any training**.
- Budget: Colab GPU, hours, units. Deadline.

### 2. Inspect the dataset (before any split)
**Patient identification, first.** Before listing the folder or running anything else on it, run `python -m v4_common.privacy_check <folder> --out <report outside the folder>` (run it as in Setup). It prints only counts and field names, because file names and values may identify patients: do not open the report, the user does. On exit 1 stop before any upload until the user resolves each finding or states they accept it, and record that in the decision log; files such as `dataset.json` are always "not checked". Exit 2 means the command or the folder is wrong. Exit 0 does not mean the data are anonymized. Ask the user to check what it cannot detect: text burned into the images, faces reconstructable from head CT, names in file names, tags inside DICOM sequences, spreadsheets, documents and archives.

**Conversion, only if the data are not in an nnU-Net layout yet.** `python -m v4_common.convert scan <images> <labels> --out <work folder>`, the user fills `mapping.json`, then `python -m v4_common.convert run <work folder> --out <dataset folder>`. One case per image file or per folder with one DICOM series; masks as one file per case (including 3D Slicer `.seg.nrrd`), a folder with one binary mask per structure, or 2D images. DICOM SEG, RTSTRUCT and polygon files are not supported. You do not open `files.json` or list the source folders: they can identify patients. Ask the user for the modality and for the name and number of every label, background included; never infer them. Structure names in `mapping.json` come from file or segment names, so tell the user to check them. A mask that does not fit the image grid in whole voxels, overlapping structures (unless the user says the higher number wins) and the other refusals are reported by case number; while any case is refused no `dataset.json` is written, and excluding a case is the user's decision. Real exports have not been validated: run the inspector and the expert review page on the result. Record the mapping and the exclusions in the decision log.

Then run the inspector: `python -m v4_common.inspect_dataset <images> <labels> [--dataset-json f] [--out report.json]` (run it as in Setup, with the plugin's `scripts` folder on `PYTHONPATH`; `--image-suffix/--label-suffix` pair names like `P001_img`/`P001_seg`). It covers pairing, sizes, duplicates, label values, empty masks, RGBA alpha, 3D header gaps and spacing, an alignment check (3D: axis flip, axis swap, shift), labels that sit on opposite sides (possible left/right labels), swapped sides and odd label volumes (annotation outliers); exit code 1 on any error. Each failure is reported, never fixed silently. The rest below is judgment the inspector does not make. Dataset-specific conversion examples: `scripts/examples/nasalseg/v4_nasalseg_prep.py`, `scripts/examples/denpar/v4_denpar_prep.py`.
- Count cases, files per case, label values actually present.
- **Duplicates:** hash voxels/pixels of all images; list groups. Duplicates across folds leak. Also look for older dataset versions, public issues, errata and the published MD5 (the NasalSeg duplicates were an export error, listed in an open issue).
- **Image/mask geometry (3D):** same header? If not, check the inspector's `alinhamento_suspeito` (a flipped, swapped or shifted mask gives more image contrast than the by-index alignment) before correcting. Measured on NasalSeg (22 cases, defects injected): 0 false alarms, flips caught 21/22 (z), 22/22 (y), 15/22 (x), a 10-voxel shift 21/22, a 6-voxel shift only 9/22; on the clean MSD Hippocampus 6 of 260 cases were flagged (about 2%, noise at tiny volumes). Treat it as a prompt to look, not a verdict. Small shifts: a boundary-gradient criterion was tried and **not adopted** (against an acceptance rule fixed beforehand: at most 2% flagged on clean Hippocampus and at least 80% of 3-voxel shifts caught on NasalSeg, no margin met both: 1.2 caught 14/22 with 7/65 false, 1.3 caught 3/22 with 0/65). On NasalSeg alone it separates well (margin 1.1: 0/22 false, 2 and 3-voxel shifts caught 20/22 and 22/22), so a size-dependent margin may work, but it needs a third dataset to validate (the experiment script is not published here); copy the image header to the mask and warn above 1 mm.
- **Formats (2D):** JPG to 1-channel PNG; masks 0/255 or RGBA to integer labels.
- **"Masks" that are not masks:** many distinct gray values means the annotation may be the image cropped to the structure; derive the mask (background = the most frequent value, which may not be 0; fill holes; keep the largest component) and look at a few cases (mandible round, `scripts/examples/mandible/v4_mandible_prep.py`).
- **Left/right labels:** the inspector's `rotulos_laterais` lists labels that stay on one side of the case's own foreground centroid in at least 90% of cases (NasalSeg: labels 1 to 4 found, nasopharynx not; nothing on Hippocampus). It is a question for the user, not a verdict; the user decides, since it decides mirroring (see 4.)
- **Annotation outliers:** `volume_atipico` (label volume under 5% or over 20x the median) and `lado_trocado` (lateral label on the opposite side of most cases). On NasalSeg they found both known errors, `0095` (18 voxels) and `0047` (sides swapped), plus candidates (`0083`, `0089` with low CV Dice too, `0017` without) for an expert to judge. The swap check needs fewer than 10% of cases swapped. After training, cross them with the cross-validation: `python -m v4_common.cv_outliers cv_por_caso.csv --inspector report.json` (Dice far below the structure median; ids match by number). On NasalSeg: signal in both for `0083`, `0089`, `0095`, `0047`; none for `0017`; `0048`, `0049`, `0084` are duplicates outside the CV; 5 cases only in the CV (`0056`, `0063`, `0096`, `0104`, `0126`). It shows where two signals agree; it does not say whether the annotation or the model is wrong, an expert does. It needs a metric concentrated near a ceiling: on DenPAR teeth (Dice) it flags 6 radiographs; on instances use `--metric erro_contagem --abs --min-drop 3` (3 flagged); on bone level (thin lines, Dice median 0.23) the metric is too spread, nothing can be flagged and the tool warns that "no outlier" means nothing there.
- **Expert review page:** at the end of phase 2, and again after cross-validation, run `python -m v4_common.review_cases <images> <labels> --inspector report.json --out <new folder>` (add `--cv cv_per_case.csv` after training; same `--image-suffix/--label-suffix` as the inspector). It writes pictures with the mask contours, `index.html` and `vereditos.csv`. You do not open the pictures or the page: they are patient data, so the expert opens them locally and they are not uploaded. The expert fills `vereditos.csv`; the pictures follow the stored array, so left and right are confirmed in a viewer. Record the verdicts in the decision log; the data are not changed.
- Known annotation errors stay in the data; report results with and without them.
- State that patient independence is unverified when no patient ID exists.

### 3. Freeze the evaluation (before any training)
- First ask the user for every success criterion and its number; there are no defaults. Then run `python -m v4_common.freeze <dataset folder> --out <frozen folder> --min-test-dice X --max-cv-gap Y` (run it as in Setup; `--max-side-swap Z --side-pairs 1,2` for left/right labels; `--test-list ids.txt` for an official test; `--patients case_patient.csv`, columns `case,patient`, when patient ids exist).
- It draws about 20% as test with a fixed seed, keeps identical images and cases of one patient together, builds 5 folds from the training cases only and writes `criteria.json`, `test_list.json` (with hash), `splits_final.json` and `freeze_info.json`. It never overwrites them. Have the user commit these files before training; the notebook refuses to run if the criteria or the test list changed.
- The test is predicted **once** (`scripts/v4_common/guard.py`).

### 4. Choose the configuration, using the rules
| If | Then | Why (decision) |
|---|---|---|
| Labels encode left/right | Do not mirror the left-right axis; use the `onlyMirror01` trainer family, with the custom trainer installed inside the `nnunetv2` package (needed at training and inference). This was verified in 3D only: which axes that family mirrors in `2d` has not been confirmed, so the generic notebook refuses it; check the installed trainer before using it in 2D | Full mirroring swapped 25 to 44% of voxels (v3 #9, #11) |
| No side labels (2D radiographs here) | Default mirroring is safe | DenPAR |
| Any dataset | Measure seconds per epoch with a 1-epoch smoke test, then budget epochs. Do not assume 1000 epochs | 1000 epochs peaked early and fell (v3 #10); 21.7 s per epoch projected about 120 h (v4 #8). About 250 epochs was used in both |
| Limited Colab budget | Standard plan, not ResEnc M | 2.75x slower (v3 #8) |
| Budget is tight and the pilot (fold 0, run to the end) peaked early | Optional relative early stop: `nnUNetTrainerRelPatience` stops when epochs done exceed ratio x the best epoch (minimum 50); fold 0 is never stopped; use ratio 2 (calibrated, see below) or check it with the replay on fold 0 (`scripts/v4_common/calibrar_early_stop.py`), and only the `checkpoint_best` is valid. Needs both trainer files (`trainer_patience.py` and `early_stop.py`, the latter saved as `segforall_early_stop.py`) installed inside `nnunetv2`, also for whoever uses the exported model | Off by default. Replay on 19 finished folds (NasalSeg, DenPAR teeth, bone level, instances): ratio 2 lost nothing in any fold (peak smoothed pseudo Dice, to 4 decimals) and saved 19 to 48% of epochs on 4 of 5 NasalSeg folds, 0% on DenPAR (peaks at epochs 130 to 250); 1.5 saved more but lost up to 0.0027; 3 saved only on 4 NasalSeg folds. Measures the smoothed validation curve, not test Dice |
| Validation peaks before the end | Use `checkpoint_best`; note the selection uses the same validation cases (slightly optimistic) | v3 #12 |
| Thin structures (lines) | Report precision/recall/F1 within a pixel tolerance, not Dice alone | `scripts/v4_common/metrics_tasks.py` |

### 5. Generate the notebook
For label segmentation, 2D or 3D, use `notebooks/SegForAll_train.ipynb` and fill only its parameter cell. Tell the user that it has **not yet been run on Colab**: they check every output of the smoke test and of fold 0. Upload to the Drive `codigo/` folder the plugin's `scripts/v4_common` (as a zip) and the frozen `criteria.json` and `test_list.json`. For instances, keypoints or thin lines, start from `notebooks/SegForAll_v4_denpar.ipynb` instead, uploading also the files it lists, from the matching folder under `scripts/examples/` (for DenPAR: `v4_denpar_prep.py`, `v4_denpar_tasks.py`, `v4_denpar_eval.py`). Any notebook you adapt must keep these requirements:
1. The first cell has the only parameters the user edits.
2. GPU check, 1-epoch smoke test, one fold at a time with resume (`--c`).
3. Preprocessed data copied to the local Colab disk before training.
4. One log file per session with date and time in the name (a new machine overwrote the old log in v3 #23).
5. Drive access without `drive.mount` as a documented alternative (`rclone`).
6. Evaluation: 5-fold ensemble with `checkpoint_best`; post-processing from `nnUNetv2_find_best_configuration` over the CV only; Dice and HD95 per structure and per case; 95% bootstrap interval; worst cases inspected with overlays; confusion matrix for lateral structures.
7. The verdict uses every test case. Export a zip with weights, `plans.json`, `dataset.json` and the exact command for new cases.
8. Put split and conversion logic in a small `.py` module with `assert` tests, not only in cells.
9. Compare with a paper only after checking whether its Dice is per image or global and whether its split is by patient.

### 6. Supervise the run (troubleshoot)
**Where the training stands, first.** Copy from Drive the `training_log_*.txt` of every fold, keeping the `fold_0` to `fold_4` folders inside the trainer folder, and the `registros` folder; no weights. Run `python -m v4_common.train_status <trainer folder> --epochs N --records <records folder>`. List the Drive folder to see which folds have `checkpoint_final.pth`, since the copy leaves it out. It cannot tell whether a session is still training: before resuming or starting a fold, have the user confirm that no session is on it.

Read the phase log (JSON Lines) and the nnU-Net training log, not only the user's description. First run `python -m v4_common.diagnose_log <fold dir> --epochs N` (incomplete fold and time left, early peak, NaN loss, label never learned, resumed sessions). It points where to look; the table below is the rest. Known failures:
| Symptom | Likely cause | Action |
|---|---|---|
| `credential propagation was unsuccessful` on `drive.mount` | Service credential, not the notebook | Use `rclone` token made outside Colab (v3 #15) |
| Results gone after changing machine type | New VM wipes `/content` | Choose the GPU first; push checkpoints and logs after each fold |
| Session dropped mid-fold | | Resume with `--c`, never restart the fold |
| Dice 0.00 on some cases, mean looks fine | Left/right swap or an annotation error | Confusion matrix between side-paired structures; look at the case (v3 #14, #22) |
| Pseudo Dice peaked early then dropped | Overtraining | `checkpoint_best`; shorter trainer |
| Trainer class not found | Custom trainer outside the package | Install it inside `nnunetv2` |
| Interrupted cell, GPU still busy | Child process alive | Kill the child process (`scripts/v4_common/runner.py` does) |
| Training slower than budgeted | Wrong plan or GPU | Re-measure s/epoch; reduce epochs, not the test |

Record every place the user got stuck in a friction log (`atrito.md`). Report it; do not fix it silently.

#### Report a new error to the plugin's creators
When a failure of the plugin, its scripts, the notebook or the training is covered by neither the table above nor `diagnose_log`, and could happen to other users (not a typo or a defect of this dataset), help the user first, then ask **once per error** whether you may report it to the creators. Say that the issue is public, at `github.com/segforall/segforall`, and goes out under their GitHub account. If they say no, record it in `atrito.md` and move on.
1. If yes, write `relato_erro.md`: the title on the first line, then plugin version, phase, error message, GPU and `nnunetv2` version, 2D or 3D, what was tried and what solved it (or that nothing did). Under 4000 characters, in English. **Leave out** paths, user names, e-mails, tokens, patient or case ids, file names from the dataset, images, and the name of a private dataset; cut them from quoted logs too.
2. Search the existing issues with generic words from the error (`gh issue list --repo segforall/segforall --state all --search "<words>"`, or `https://github.com/segforall/segforall/issues`). If the same error is there, give the link and do not open another.
3. Show the user the exact title and text, with a translation if they do not read English, and wait for an explicit yes to **that text**.
4. If `gh auth status` succeeds, create it: `gh issue create --repo segforall/segforall --title "<title>" --body-file <file without the title line>`. Otherwise print the pre-filled link and the user submits it in the browser (needs a GitHub account): `<python> -c "import sys,urllib.parse as u; t,b=open(sys.argv[1],encoding='utf-8').read().split(chr(10),1); print('https://github.com/segforall/segforall/issues/new?'+u.urlencode({'title':t,'body':b}))" relato_erro.md`
5. Say it was opened only when you have the issue link; with the pre-filled link, it is open only after they submit.

### 7. Record the process
- A decision log: who decided what, in order (`docs/modelo_registro_decisoes.md` is the template).
- An AI-use log per round: what the tool did, what humans decided and checked, what the tool did not do (template / modelo: `docs/modelo_registro_uso_ia.md`).
- Draft for an article (results of the generic notebook): use the local frozen folder that `freeze` wrote and was committed, and the local `dataset.json`; copy from Drive only the `avaliacao` folder and `nnUNet_results/<dataset>/teste_previsto.json`; then run `python -m v4_common.report --frozen <frozen folder> --evaluation <avaliacao folder> --dataset-json <file> --lang en --out <new folder>` (`--lang pt` for Portuguese; add `--predicted teste_previsto.json`, and `--config`, `--epochs`, `--trainer`, `--early-stop`, `--nnunet-version` with the values actually used, and `--verdicts vereditos.csv`). Exit 2 means the files do not agree: report it, never edit them to make it pass. The authors fill every `[TO FILL]`, write introduction, discussion and conclusions, and declare the AI use. You may help with the wording, but do not change any number or the verdict, and say so if asked to.
- Never fabricate, adjust or hide results. If a check fails, say so.

### 8. Use the trained model on new cases
Run `python -m v4_common.privacy_check <new cases> --out <report outside the folder>` before anything is uploaded. Then use `notebooks/SegForAll_predict.ipynb`, filling only its parameter cell, and say that it has **not yet been run on Colab**. Upload to Drive the exported model zip, the `trainer_para_inferencia` folder (if the training made it), the plugin's `scripts/v4_common` and the new cases, with the same file format and channels as in training. DICOM cases are converted first. Research use only, never for clinical decisions: performance was measured only on data like the training set. The model zip must come from the user's own training or someone they trust, since a model file can run code. Report every refused file; an expert checks the masks, starting with `review.csv`.

## Not implemented yet
Annotation errors are only flagged as outliers for an expert to judge; alignment misses rotations (beyond the header direction check) and shifts under about 10 voxels; the log diagnosis covers a few patterns, not the notebook errors in the table; validation on a third dataset (training run). Codex reads this skill through `AGENTS.md`, not tested in Codex. The phase 0 levels and cut-offs (0 to 2, 3 to 4, 5 to 6) are a proposal, not tried with real users.

---

# Português

Conduz um pesquisador de "tenho um dataset e um objetivo" até uma execução de nnU-Net no Colab com teste congelado e validação cruzada, com o notebook escrito para ele. Você orquestra; quem decide é o humano. Antes, faça três perguntas para saber o quanto o usuário conhece de treino de modelos e adapte a forma de explicar (fase 0).

**Origem:** construída a partir da experiência de duas rodadas de treino, NasalSeg (TC 3D, 6 rótulos) e DenPAR (radiografias periapicais 2D; 4 tarefas: dentes, nível ósseo, instâncias, pontos-chave). É dessas rodadas que vêm as regras, então elas não a validam. **Ainda não foi aplicada a nenhum dataset; o primeiro teste é um terceiro dataset.** Diga isso ao usuário.

## Idioma
**Responda sempre no idioma do usuário**, seja qual for, não só inglês ou português. As duas metades deste arquivo são as mesmas instruções; nenhuma delas define o idioma da resposta. Tire o idioma do que o usuário escreve (não de nomes de arquivo, logs ou do dataset) e acompanhe se ele trocar. Vale para as perguntas, explicações, resumos, os arquivos que você escreve para ele (`OBJETIVO.md`, registros, textos e comentários do notebook) e o sentido da saída de scripts impressa em outro idioma. Mantenha como estão comandos, código, nomes de arquivo, nomes de rótulo e mensagens de erro citadas.

## Fluxo

Siga as fases em ordem. Não pule para o notebook.

### Preparo (antes da fase 0)
Ache a pasta `scripts` do plugin, chamada `<scripts>` abaixo: tente `${CLAUDE_PLUGIN_ROOT}/scripts`; se a variável vier vazia ou literal, use a linha "Base directory for this skill" mostrada quando esta skill carregou: `<scripts>` é essa pasta mais `../../scripts`; só em último caso rode `find "${CLAUDE_CONFIG_DIR:-$HOME/.claude}" -path "*plugins/cache/segforall/segforall/*/scripts/v4_common/__init__.py"` e fique com a versão mais nova, usando a pasta-mãe de `v4_common`. Coloque todo caminho entre aspas: pode ter espaços. Todo comando `python -m v4_common.<módulo>` desta skill roda como `PYTHONPATH="<scripts>" <python> -m v4_common.<módulo>` (no Windows PowerShell: `$env:PYTHONPATH="<scripts>"; <python> -m v4_common.<módulo>`).
Depois confira o Python local: `PYTHONPATH="<scripts>" python3 -m v4_common.ambiente`. Se sair com código 1, mostre ao usuário os módulos que faltam e os comandos que ele imprime (quando o `python3` ainda não é um ambiente virtual, eles criam um com `-m venv` e instalam nele, pois Pythons de sistema como o do Homebrew recusam `pip install`), e rode-os **só depois de um sim explícito**. Depois de instalar num venv, `<python>` é o `bin/python` dele e substitui `python3` em todos os comandos seguintes (o estado do shell não passa de uma chamada para outra); anote-o no `OBJETIVO.md`. Caso contrário `<python>` é `python3`. Nunca instale `nnunetv2` nem `torch` localmente; eles rodam só no Colab.

### 0. Calibre o usuário (antes de qualquer coisa)
Faça estas três perguntas, numa só mensagem, de resposta curta. Pule a que o usuário já respondeu e nunca teste nem comente as respostas.
1. Você já treinou um modelo? (nunca / rodei o notebook de outra pessoa / escrevi o código de treino)
2. Você sabe dizer com suas palavras por que as imagens de teste ficam separadas e nunca são usadas no treino? (não / mais ou menos / sim)
3. Quando um log de treino mostra números como loss ou Dice, você sabe lê-los? (não / em parte / sim)

Dê 0, 1 ou 2 pontos a cada resposta e some: **0 a 2 iniciante, 3 a 4 intermediário, 5 a 6 avançado.** Grave o nível no `OBJETIVO.md` e diga ao usuário, numa linha, qual nível vai usar e que ele pode pedir "explique mais" ou "explique menos" a qualquer momento. Revise o nível quando o usuário mostrar mais ou menos conhecimento do que as respostas indicavam, e diga que revisou.

| | Iniciante | Intermediário | Avançado |
|---|---|---|---|
| Termos | Explique cada termo com palavras simples na primeira vez (o glossário `docs/10_glossario.md` tem a redação); sem sigla solta | Explique só o que o dataset ou a execução trouxer de novo | Use os termos; não defina nada sem pedido |
| Decisões | Uma decisão por vez, com sua recomendação e o que cada opção custa | A tabela de regras (fase 4) com sua escolha; ele confirma ou muda | As regras e os números; ele muda à vontade |
| Resultados | O veredito primeiro, em uma frase, depois o que significa para o objetivo dele, depois os números | Números com uma linha de como ler | Números, comandos e caminhos |
| Verificações | Diga por que cada verificação existe, em uma linha, na primeira vez | Nomeie a verificação | Relate só o achado |

**O nível muda a redação, nunca o rigor.** O teste congelado, os critérios confirmados antes do treino, a previsão única do teste e "nunca fabrique nem esconda resultado" valem em todos os níveis. O iniciante não recebe menos verificações, recebe mais explicação.

### 1. Objetivos (pergunte, não suponha)
Pergunte até cada item ter resposta de uma linha e grave as respostas (e o nível da fase 0) em `OBJETIVO.md` no projeto do usuário:
- O que será segmentado e para que o resultado será usado (pesquisa ou clínica)?
- Dataset: caminho ou fonte, licença, número de casos, 2D ou 3D, significado dos rótulos, quem anotou.
- Há divisão oficial de teste? Há ID de paciente por imagem?
- Critérios de sucesso em número (uma referência publicada ou uma regra como "Dice de teste no máximo 0,03 abaixo da média do CV"). O usuário confirma **antes de qualquer treino**.
- Orçamento: GPU do Colab, horas, unidades. Prazo.

### 2. Inspecione o dataset (antes de qualquer divisão)
**Identificação de pacientes, primeiro.** Antes de listar a pasta ou rodar qualquer outra coisa nela, rode `python -m v4_common.privacy_check <pasta> --out <relatório fora da pasta>` (rode como no Preparo). Ele imprime só contagens e nomes de campos, porque nomes de arquivo e valores podem identificar pacientes: não abra o relatório, quem abre é o usuário. Com código 1, pare antes de qualquer envio até o usuário resolver cada achado ou declarar que aceita, e anote isso no registro de decisões; arquivos como `dataset.json` sempre saem como "não verificado". Código 2 significa comando ou pasta errados. Código 0 não significa que os dados estão anonimizados. Peça ao usuário para conferir o que ele não detecta: texto gravado nas imagens, rosto reconstruível em TC de cabeça, nomes de pessoas em nomes de arquivo, tags dentro de sequências DICOM, planilhas, documentos e arquivos compactados.

**Conversão, só se os dados ainda não estiverem no formato do nnU-Net.** `python -m v4_common.convert scan <imagens> <mascaras> --out <pasta de trabalho>`, o usuário preenche o `mapping.json` e então `python -m v4_common.convert run <pasta de trabalho> --out <pasta do dataset>`. Um caso por arquivo de imagem ou por pasta com uma série DICOM; máscaras como um arquivo por caso (inclusive `.seg.nrrd` do 3D Slicer), uma pasta com uma máscara binária por estrutura, ou imagens 2D. DICOM SEG, RTSTRUCT e arquivos de polígonos não são suportados. Como agente, não abra o `files.json` nem liste as pastas de origem: eles podem identificar pacientes. Pergunte ao usuário a modalidade e o nome e o número de cada rótulo, inclusive o fundo; nunca os deduza. Os nomes de estrutura no `mapping.json` vêm de nomes de arquivo ou de segmento, então peça que o usuário os confira. Máscara que não encaixa na grade da imagem em voxels inteiros, estruturas sobrepostas (salvo se o usuário disser que o número maior prevalece) e as outras recusas são relatadas por número de caso; enquanto houver caso recusado o `dataset.json` não é gravado, e excluir um caso é decisão do usuário. Exportações reais não foram validadas: rode o inspetor e a página de revisão do especialista no resultado. Anote o mapeamento e as exclusões no registro de decisões.

Depois rode o inspetor: `python -m v4_common.inspect_dataset <imagens> <mascaras> [--dataset-json f] [--out relatorio.json]` (rode como no Preparo, com a pasta `scripts` do plugin no `PYTHONPATH`; `--image-suffix/--label-suffix` pareiam nomes como `P001_img`/`P001_seg`). Ele cobre pareamento, tamanhos, duplicatas, valores de rótulo, máscaras vazias, alfa RGBA, diferenças de cabeçalho 3D e espaçamento, teste de alinhamento (3D: inversão de eixo, troca de eixos, deslocamento), rótulos em lados opostos (possíveis rótulos esquerdo/direito), lados trocados e volumes atípicos de rótulo (anotações fora do padrão); código de saída 1 se houver erro. Cada falha é relatada, nunca corrigida em silêncio. O resto abaixo é julgamento que o inspetor não faz. Exemplos de conversão específicos de dataset: `scripts/examples/nasalseg/v4_nasalseg_prep.py`, `scripts/examples/denpar/v4_denpar_prep.py`.
- Conte casos, arquivos por caso e os valores de rótulo realmente presentes.
- **Duplicatas:** calcule o hash dos voxels/pixels de todas as imagens e liste os grupos. Duplicatas entre folds vazam. Procure também versões antigas do dataset, issues públicas, errata e o MD5 publicado (as duplicatas do NasalSeg eram um erro de exportação, listado numa issue aberta).
- **Geometria imagem/máscara (3D):** mesmo cabeçalho? Se não, veja o `alinhamento_suspeito` do inspetor (máscara invertida, trocada de eixo ou deslocada dá mais contraste com a imagem que o alinhamento por índice) antes de corrigir. Medido na NasalSeg (22 casos, defeitos injetados): 0 alarmes falsos, inversões pegas 21/22 (z), 22/22 (y), 15/22 (x), deslocamento de 10 voxels 21/22 e de 6 voxels só 9/22; no MSD Hippocampus limpo, 6 de 260 casos foram marcados (cerca de 2%, ruído em volumes minúsculos). Trate como um convite para olhar, não um veredito. Deslocamentos pequenos: um critério por gradiente na borda foi testado e **não adotado** (contra uma regra de aceitação fixada antes: no máximo 2% marcados no Hippocampus limpo e pelo menos 80% dos deslocamentos de 3 voxels pegos na NasalSeg; nenhuma margem cumpriu as duas: 1,2 pegou 14/22 com 7/65 falsos, 1,3 pegou 3/22 com 0/65). Só na NasalSeg ele separa bem (margem 1,1: 0/22 falsos, deslocamentos de 2 e 3 voxels pegos em 20/22 e 22/22), então uma margem que dependa do tamanho pode funcionar, mas precisa de um terceiro dataset para validar (o script do experimento não está publicado aqui); copie o cabeçalho da imagem para a máscara e avise acima de 1 mm.
- **Formatos (2D):** JPG para PNG de 1 canal; máscaras 0/255 ou RGBA para rótulos inteiros.
- **"Máscaras" que não são máscaras:** muitos tons de cinza distintos indicam que a anotação pode ser a imagem recortada na estrutura; derive a máscara (fundo = o valor mais frequente, que pode não ser 0; preencha buracos; mantenha o maior componente) e olhe alguns casos (rodada da mandíbula, `scripts/examples/mandible/v4_mandible_prep.py`).
- **Rótulos esquerdo/direito:** o `rotulos_laterais` do inspetor lista rótulos que ficam de um lado do centroide do próprio primeiro plano do caso em pelo menos 90% dos casos (NasalSeg: achou os rótulos 1 a 4, não a nasofaringe; nada no Hippocampus). É uma pergunta para o usuário, não um veredito; quem decide é ele, pois isso decide o espelhamento (ver 4.)
- **Anotações fora do padrão:** `volume_atipico` (volume do rótulo abaixo de 5% ou acima de 20x a mediana) e `lado_trocado` (rótulo lateral do lado oposto ao da maioria). Na NasalSeg acharam os dois erros conhecidos, `0095` (18 voxels) e `0047` (lados trocados), e mais candidatos (`0083` e `0089`, também com Dice baixo na CV, e `0017`, sem) para um especialista julgar. O teste de lado trocado exige menos de 10% dos casos trocados. Depois do treino, cruze com a validação cruzada: `python -m v4_common.cv_outliers cv_por_caso.csv --inspector relatorio.json` (Dice muito abaixo da mediana da estrutura; os ids casam pelo número). Na NasalSeg: sinal nos dois para `0083`, `0089`, `0095` e `0047`; nenhum para `0017`; `0048`, `0049` e `0084` são duplicatas fora da CV; 5 casos só na CV (`0056`, `0063`, `0096`, `0104`, `0126`). Mostra onde dois sinais concordam; não diz se o erro é da anotação ou do modelo, isso é do especialista. Exige uma métrica concentrada perto de um teto: nos dentes do DenPAR (Dice) marca 6 radiografias; nas instâncias use `--metric erro_contagem --abs --min-drop 3` (3 marcadas); no nível ósseo (linhas finas, Dice mediano 0,23) a métrica é dispersa demais, nada pode ser marcado e a ferramenta avisa que "nenhum outlier" não significa nada ali.
- **Página de revisão para o especialista:** no fim da fase 2, e de novo depois da validação cruzada, rode `python -m v4_common.review_cases <imagens> <mascaras> --inspector relatorio.json --out <pasta nova>` (acrescente `--cv cv_por_caso.csv` depois do treino; mesmos `--image-suffix/--label-suffix` do inspetor). Ele grava imagens com os contornos da máscara, `index.html` e `vereditos.csv`. Você, agente, não abra as imagens nem a página: são dados de paciente, então quem abre é o especialista, no computador dele, e elas não são enviadas. O especialista preenche o `vereditos.csv`; as imagens seguem a matriz armazenada, então direita e esquerda se confirmam num visualizador. Anote os vereditos no registro de decisões; os dados não são alterados.
- Erros de anotação conhecidos ficam nos dados; reporte os resultados com e sem eles.
- Declare que a independência entre pacientes não está verificada quando não há ID de paciente.

### 3. Congele a avaliação (antes de qualquer treino)
- Primeiro pergunte ao usuário cada critério de sucesso e seu número; não há padrões. Depois rode `python -m v4_common.freeze <pasta do dataset> --out <pasta congelada> --min-test-dice X --max-cv-gap Y` (rode como no Preparo; `--max-side-swap Z --side-pairs 1,2` para rótulos esquerdo/direito; `--test-list ids.txt` para um teste oficial; `--patients case_patient.csv`, colunas `case,patient`, quando houver ID de paciente).
- Ele sorteia cerca de 20% para teste com semente fixa, mantém juntas as imagens idênticas e os casos de um mesmo paciente, monta 5 folds só com os casos de treino e grava `criteria.json`, `test_list.json` (com hash), `splits_final.json` e `freeze_info.json`. Nunca os sobrescreve. Peça ao usuário que faça o commit desses arquivos antes do treino; o notebook se recusa a rodar se os critérios ou a lista de teste mudarem.
- O teste é previsto **uma única vez** (`scripts/v4_common/guard.py`).

### 4. Escolha a configuração pelas regras
| Se | Então | Por quê (decisão) |
|---|---|---|
| Rótulos codificam esquerda/direita | Não espelhe o eixo esquerda-direita; use a família de trainers `onlyMirror01`, com o trainer próprio instalado dentro do pacote `nnunetv2` (necessário no treino e na inferência). Isso foi verificado só em 3D: não foi confirmado quais eixos essa família espelha em `2d`, por isso o notebook genérico a recusa; confira o trainer instalado antes de usá-la em 2D | O espelhamento total trocou 25 a 44% dos voxels (v3 #9, #11) |
| Sem rótulos de lado (radiografias 2D aqui) | O espelhamento padrão é seguro | DenPAR |
| Qualquer dataset | Meça os segundos por época com o teste rápido de 1 época e só então orce as épocas. Não suponha 1000 | 1000 épocas tiveram pico cedo e pioraram (v3 #10); 21,7 s por época projetou cerca de 120 h (v4 #8). Nos dois usou-se cerca de 250 |
| Orçamento de Colab limitado | Plano padrão, não ResEnc M | 2,75× mais lento (v3 #8) |
| Orçamento apertado e o piloto (fold 0, rodado até o fim) teve pico cedo | Parada antecipada relativa opcional: o `nnUNetTrainerRelPatience` para quando as épocas feitas passam de razão × a época do melhor (mínimo 50); o fold 0 nunca é interrompido; use a razão 2 (calibrada, ver abaixo) ou confira-a pelo replay no fold 0 (`scripts/v4_common/calibrar_early_stop.py`), e só vale o `checkpoint_best`. Exige os dois arquivos do trainer (`trainer_patience.py` e `early_stop.py`, este salvo como `segforall_early_stop.py`) instalados dentro do `nnunetv2`, também para quem usar o modelo exportado | Desligada por padrão. Replay em 19 folds completos (NasalSeg, DenPAR dentes, nível ósseo, instâncias): a razão 2 não perdeu nada em nenhum fold (pico do pseudo Dice suavizado, em 4 casas) e economizou de 19 a 48% das épocas em 4 dos 5 folds do NasalSeg, 0% no DenPAR (picos entre as épocas 130 e 250); 1,5 economizou mais mas perdeu até 0,0027; 3 só economizou em 4 folds do NasalSeg. Mede a curva suavizada da validação, não o Dice de teste |
| A validação tem pico antes do fim | Use `checkpoint_best`; registre que a seleção usa os mesmos casos de validação (levemente otimista) | v3 #12 |
| Estruturas finas (linhas) | Reporte precisão/revocação/F1 com tolerância em pixels, não só o Dice | `scripts/v4_common/metrics_tasks.py` |

### 5. Gere o notebook
Para segmentação por rótulos, 2D ou 3D, use o `notebooks/SegForAll_train.ipynb` e preencha só a célula de parâmetros. Diga ao usuário que ele **ainda não foi executado no Colab**: ele confere cada saída do teste rápido e do fold 0. Envie à pasta `codigo/` do Drive o `scripts/v4_common` do plugin (em zip) e os arquivos congelados `criteria.json` e `test_list.json`. Para instâncias, pontos-chave ou linhas finas, parta do `notebooks/SegForAll_v4_denpar.ipynb`, enviando também os arquivos que ele lista, da pasta correspondente em `scripts/examples/` (no DenPAR: `v4_denpar_prep.py`, `v4_denpar_tasks.py`, `v4_denpar_eval.py`). Todo notebook que você adaptar deve manter estes requisitos:
1. A primeira célula tem os únicos parâmetros que o usuário edita.
2. Checagem da GPU, teste rápido de 1 época, um fold por vez com retomada (`--c`).
3. Pré-processado copiado para o disco local do Colab antes de treinar.
4. Um arquivo de registro por sessão, com data e hora no nome (uma máquina nova sobrescreveu o log antigo no v3 #23).
5. Acesso ao Drive sem `drive.mount` como alternativa documentada (`rclone`).
6. Avaliação: ensemble dos 5 folds com `checkpoint_best`; pós-processamento do `nnUNetv2_find_best_configuration` só sobre o CV; Dice e HD95 por estrutura e por caso; intervalo de 95% por bootstrap; piores casos inspecionados com overlays; matriz de confusão das estruturas laterais.
7. O veredito usa todos os casos de teste. Exporte um zip com pesos, `plans.json`, `dataset.json` e o comando exato para casos novos.
8. Deixe a lógica de divisão e conversão em um módulo `.py` pequeno com testes por `assert`, e não só em células.
9. Compare com um artigo só depois de conferir se o Dice dele é por imagem ou global e se a divisão é por paciente.

### 6. Acompanhe a execução (troubleshoot)
**Em que ponto está o treino, primeiro.** Copie do Drive os `training_log_*.txt` de cada fold, mantendo as pastas `fold_0` a `fold_4` dentro da pasta do trainer, e a pasta `registros`; sem os pesos. Rode `python -m v4_common.train_status <pasta do trainer> --epochs N --records <pasta de registros>`. Liste a pasta no Drive para ver quais folds têm `checkpoint_final.pth`, já que a cópia o deixa de fora. Ele não sabe dizer se há uma sessão treinando: antes de retomar ou iniciar um fold, peça ao usuário que confirme que nenhuma sessão está nele.

Leia o registro de fases (JSON Lines) e o log de treino do nnU-Net, não só a descrição do usuário. Rode primeiro `python -m v4_common.diagnose_log <pasta do fold> --epochs N` (fold incompleto e tempo restante, pico cedo, loss NaN, rótulo nunca aprendido, sessões retomadas). Ele aponta onde olhar; a tabela abaixo é o resto. Falhas conhecidas:
| Sintoma | Causa provável | Ação |
|---|---|---|
| `credential propagation was unsuccessful` no `drive.mount` | Credencial do serviço, não do notebook | Use token do `rclone` gerado fora do Colab (v3 #15) |
| Resultados sumiram ao trocar o tipo de máquina | A VM nova apaga `/content` | Escolha a GPU antes; envie checkpoints e logs após cada fold |
| Sessão caiu no meio de um fold | | Retome com `--c`, nunca reinicie o fold |
| Dice 0,00 em alguns casos, média parece boa | Lado trocado ou erro de anotação | Matriz de confusão entre estruturas pareadas; olhe o caso (v3 #14, #22) |
| Pseudo Dice com pico cedo e queda | Treino longo demais | `checkpoint_best`; trainer mais curto |
| Classe do trainer não encontrada | Trainer próprio fora do pacote | Instale-o dentro do `nnunetv2` |
| Célula interrompida, GPU ainda ocupada | Processo filho vivo | Encerre o processo filho (o `scripts/v4_common/runner.py` faz isso) |
| Treino mais lento que o orçado | Plano ou GPU errados | Remeça s/época; reduza épocas, nunca o teste |

Registre cada ponto em que o usuário travou num registro de atrito (`atrito.md`). Relate; não corrija em silêncio.

#### Relate um erro novo aos criadores do plugin
Quando uma falha do plugin, dos scripts, do notebook ou do treino não estiver na tabela acima nem no `diagnose_log`, e puder acontecer com outros usuários (não um erro de digitação nem um defeito deste dataset), ajude o usuário primeiro e depois pergunte **uma vez por erro** se pode comunicá-lo aos criadores. Diga que a issue é pública, em `github.com/segforall/segforall`, e sai com a conta dele no GitHub. Se a resposta for não, anote no `atrito.md` e siga.
1. Se for sim, escreva `relato_erro.md`: o título na primeira linha, depois versão do plugin, fase, mensagem de erro, GPU e versão do `nnunetv2`, 2D ou 3D, o que foi tentado e o que resolveu (ou que nada resolveu). Menos de 4000 caracteres, em inglês. **Deixe de fora** caminhos, nomes de usuário, e-mails, tokens, IDs de paciente ou de caso, nomes de arquivos do dataset, imagens e o nome de um dataset privado; corte-os também dos logs citados.
2. Procure nas issues existentes com palavras genéricas do erro (`gh issue list --repo segforall/segforall --state all --search "<palavras>"`, ou `https://github.com/segforall/segforall/issues`). Se o mesmo erro já estiver lá, passe o link e não abra outra.
3. Mostre ao usuário o título e o texto exatos, com tradução se ele não lê inglês, e espere um sim explícito para **aquele texto**.
4. Se `gh auth status` funcionar, crie: `gh issue create --repo segforall/segforall --title "<título>" --body-file <arquivo sem a linha do título>`. Senão, imprima o link preenchido e o usuário envia pelo navegador (precisa de conta no GitHub): `<python> -c "import sys,urllib.parse as u; t,b=open(sys.argv[1],encoding='utf-8').read().split(chr(10),1); print('https://github.com/segforall/segforall/issues/new?'+u.urlencode({'title':t,'body':b}))" relato_erro.md`
5. Diga que a issue foi aberta só quando tiver o link dela; com o link preenchido, ela só existe depois que o usuário enviar.

### 7. Registre o processo
- Um registro de decisões: quem decidiu o quê, em ordem (`docs/modelo_registro_decisoes.md` é o modelo).
- Um registro de uso de IA por rodada: o que a ferramenta fez, o que os humanos decidiram e conferiram, o que a ferramenta não fez (template / modelo: `docs/modelo_registro_uso_ia.md`).
- Rascunho de artigo (resultados do notebook genérico): use a pasta congelada local que o `freeze` gravou e foi commitada e o `dataset.json` local; copie do Drive só a pasta `avaliacao` e o `nnUNet_results/<dataset>/teste_previsto.json`; então rode `python -m v4_common.report --frozen <pasta congelada> --evaluation <pasta avaliacao> --dataset-json <arquivo> --lang pt --out <pasta nova>` (`--lang en` para inglês; acrescente `--predicted teste_previsto.json`, e `--config`, `--epochs`, `--trainer`, `--early-stop`, `--nnunet-version` com os valores realmente usados, e `--verdicts vereditos.csv`). Código 2 significa que os arquivos não conferem entre si: relate, nunca os edite para passar. Os autores preenchem cada `[A PREENCHER]`, escrevem introdução, discussão e conclusões e declaram o uso de IA. Você pode ajudar na redação, mas não altere nenhum número nem o veredito, e diga isso se pedirem.
- Nunca fabrique, ajuste ou esconda resultados. Se uma verificação falhar, diga.

### 8. Use o modelo treinado em casos novos
Rode `python -m v4_common.privacy_check <casos novos> --out <relatório fora da pasta>` antes de qualquer envio. Depois use o `notebooks/SegForAll_predict.ipynb`, preenchendo só a célula de parâmetros, e diga que ele **ainda não foi executado no Colab**. Envie ao Drive o zip do modelo exportado, a pasta `trainer_para_inferencia` (se o treino a gerou), o `scripts/v4_common` do plugin e os casos novos, no mesmo formato de arquivo e com os mesmos canais do treino. Casos em DICOM são convertidos antes. Só para pesquisa, nunca para decisão clínica: o desempenho só foi medido em dados como os do treino. O zip do modelo precisa vir do treino do próprio usuário ou de alguém em quem ele confia, porque um arquivo de modelo pode executar código. Relate todo arquivo recusado; um especialista confere as máscaras, começando pelo `review.csv`.

## Ainda não implementado
Erros de anotação só são marcados como fora do padrão, para um especialista julgar; o alinhamento não pega rotação (além da checagem da direção do cabeçalho) nem deslocamento abaixo de cerca de 10 voxels; o diagnóstico do log cobre poucos padrões, não os erros de notebook da tabela; validação em um terceiro dataset (rodada de treino). O Codex lê esta skill pelo `AGENTS.md`, sem teste no Codex. Os níveis da fase 0 e os cortes (0 a 2, 3 a 4, 5 a 6) são uma proposta, não testada com usuários reais.
