# Glossário

Explicação, em linguagem simples, dos termos que aparecem neste registro. Escrito para quem pesquisa na área da saúde e não tem formação em computação: a ideia é que dê para entender o processo sem conhecer inteligência artificial.

## O problema

**Segmentação.** Marcar, em cada ponto de uma imagem, a que estrutura ele pertence (por exemplo, "isto é seio maxilar direito"). Feita à mão, leva muito tempo; a segmentação automática faz o mesmo em minutos.

**TC (tomografia computadorizada).** Exame que gera um volume 3D, formado por dezenas ou centenas de cortes (fatias) empilhados.

**Voxel.** O "pixel" do volume 3D: um cubinho da imagem. O volume de uma estrutura é o número de voxels dela vezes o tamanho de um voxel.

**Spacing (espaçamento).** O tamanho real de um voxel, em milímetros. Sem ele, não dá para converter voxels em mL nem medir distâncias.

**Máscara (rótulo, *label*).** Imagem do mesmo tamanho da TC em que cada voxel recebe um número: 0 para fundo e 1 a 5 para as estruturas (seios maxilares D/E, cavidades nasais D/E e nasofaringe).

**Overlay.** A máscara desenhada em contorno colorido sobre a TC, para conferir a olho se a segmentação faz sentido.

**Estrutura de referência (*ground truth*, padrão-ouro).** A segmentação feita por humanos que usamos como gabarito para medir o modelo.

### Exemplo visual

![TC, máscara e overlay do caso P009](evidencias/glossario/p009_tc_mascara_overlay.png)

Caso P009 do NasalSeg (CC BY 4.0). Esquerda: a **TC** (cortes axial, em cima, e coronal, embaixo). Centro: a **máscara** com um número/cor por estrutura. Direita: o **overlay**, com os contornos sobre a TC. A máscara mostrada é a previsão do modelo v3, só para ilustrar; esse caso fez parte do treino, então não serve como medida de desempenho. Pela convenção radiológica, o lado direito do paciente aparece à esquerda da imagem. A figura é gerada por [`gerar_figura.py`](evidencias/glossario/gerar_figura.py).

## Inteligência artificial

**Rede neural / modelo.** Programa que aprende, a partir de exemplos, a fazer uma tarefa. Aqui, os exemplos são TCs já segmentadas por especialistas.

**nnU-Net.** Ferramenta de código aberto que monta e treina esse tipo de modelo para imagens médicas, escolhendo sozinha a maior parte das configurações. É o que torna o processo acessível a quem não é especialista.

**Treino (treinamento).** A fase em que o modelo aprende, vendo os exemplos muitas vezes. É a parte demorada e cara (horas de GPU).

**Inferência.** Usar o modelo já treinado para segmentar uma TC nova. É rápida (minutos), não ensina nada ao modelo e é o que o pesquisador usa no dia a dia. O `05_inference/` serve para isso.

**Época.** Uma passada completa do modelo por todos os exemplos de treino. Treinamos 250 épocas por fold.

**Pesos (*checkpoint*).** O "conhecimento" do modelo, guardado em arquivo. O *checkpoint best* é o ponto do treino com melhor resultado na validação; o *final* é o último.

**GPU.** Placa de vídeo usada para acelerar os cálculos. Treinar sem GPU é inviável; inferir sem GPU funciona, mas devagar.

**Google Colab.** Serviço do Google que empresta uma GPU pelo navegador, sem instalar nada. É como este trabalho roda sem infraestrutura própria.

## Preparação e treino

**Dataset.** O conjunto de TCs com suas máscaras. Aqui, o NasalSeg (130 casos publicados, 107 imagens distintas).

**Duplicata.** A mesma imagem repetida com nomes diferentes. Se ficar no treino e na validação ao mesmo tempo, o modelo "decora" e o resultado parece melhor do que é. Por isso mantivemos só uma cópia de cada.

**Fingerprinting (impressão digital do dataset).** Etapa automática do nnU-Net que mede o conjunto (tamanhos, espaçamentos, intensidades) e, com isso, decide como treinar. O artigo original do NasalSeg não detalha essas escolhas.

**Plano (*plans*).** O resultado do fingerprinting: tamanho do recorte, tamanho do lote e arquitetura. Usamos o plano padrão (`nnUNetPlans`, `3d_fullres`).

**Pré-processamento.** Ajustes feitos antes do treino: reamostrar para o mesmo espaçamento, normalizar a intensidade e recortar a região útil.

**Aumento de dados (*data augmentation*).** Variações artificiais das imagens de treino (girar, espelhar, mudar o contraste) para o modelo generalizar. Desligamos o espelhamento esquerda-direita, porque trocava os lados direito e esquerdo.

**Validação cruzada (CV, 5 folds).** Dividimos as 107 imagens em 5 grupos (folds). Treinamos 5 modelos; em cada um, um grupo é separado para teste e os outros 4 treinam. Assim todas as imagens são testadas sem terem sido vistas no treino, sem precisar de um conjunto de teste à parte.

**Ensemble.** Usar os 5 modelos juntos e combinar as respostas deles. O resultado costuma ser mais estável que o de um modelo só.

**Pós-processamento.** Limpeza da segmentação final (por exemplo, remover ilhas pequenas isoladas).

## Avaliação

**Dice.** Mede quanto a segmentação do modelo coincide com a de referência: 1 é coincidência perfeita e 0 é nenhuma. Neste trabalho a média da validação cruzada ficou em 0,9365.

**HD95 (distância de Hausdorff 95%).** Mostra o quão longe, em milímetros, ficam os piores pontos do contorno (ignorando os 5% mais extremos). Complementa o Dice, que não enxerga erros pequenos e distantes.

**Matriz de confusão.** Tabela que mostra, para cada estrutura, onde o modelo colocou os voxels. Revelou a troca entre lado direito e esquerdo no primeiro treino.

**Validação externa.** Testar o modelo em exames de outro hospital ou scanner. Ainda não foi feita; os resultados valem para dados parecidos com os do treino.

## Formatos e ferramentas

**DICOM.** Formato padrão dos exames saídos do tomógrafo (uma pasta com um arquivo por corte).

**NIfTI (`.nii`, `.nii.gz`) e NRRD (`.nrrd`).** Formatos de arquivo único para volumes 3D, comuns em pesquisa. O notebook de inferência aceita esses dois e uma pasta DICOM.

**3D Slicer.** Programa gratuito para ver e editar volumes e máscaras 3D.

**Notebook.** Documento que mistura texto e código executável, dividido em células que se rodam em ordem. É a interface de uso no Colab.

**rclone.** Ferramenta que copia arquivos entre o computador e o Google Drive, sem precisar do navegador. Dá acesso à sua conta; por isso, revogue-o ao terminar.

**Sessão (`s01`, `s02`, …).** Neste projeto, cada rodada de inferência, com uma pasta `entrada/` (TCs) e uma `saida/` (resultados).
