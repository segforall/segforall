"""Figura do glossario: TC, mascara e overlay do caso P009 (NasalSeg, CC BY 4.0).
Uso: python gerar_figura.py TC.nrrd MASCARA.nii.gz saida.png  (a mascara e a predicao do modelo v3)"""
import sys

import matplotlib
import numpy as np
import SimpleITK as sitk

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

NOMES = ["seio maxilar direito", "seio maxilar esquerdo", "cavidade nasal direita", "cavidade nasal esquerda", "nasofaringe"]
CORES = ["lime", "cyan", "yellow", "orange", "magenta"]
ct_p, m_p, out = sys.argv[1:4]
ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_p))
m = sitk.GetArrayFromImage(sitk.ReadImage(m_p))
z = int(np.argmax((m > 0).sum(axis=(1, 2))))
y = int(np.argmax((m > 0).sum(axis=(0, 2))))
cmap = ListedColormap(["none", *CORES])
fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"height_ratios": [1.6, 0.6]})
for row, (im, lb, asp, nome) in enumerate(((ct[z], m[z], 1.0, f"corte axial {z}"), (ct[:, y], m[:, y], 0.4, f"corte coronal {y}"))):
    ax[row, 0].imshow(im, cmap="gray", vmin=-1000, vmax=500, aspect=asp)
    ax[row, 1].imshow(lb, cmap=cmap, vmin=0, vmax=5, interpolation="nearest", aspect=asp)
    ax[row, 2].imshow(im, cmap="gray", vmin=-1000, vmax=500, aspect=asp)
    for lab in np.unique(lb[lb > 0]):
        ax[row, 2].contour(lb == lab, levels=[0.5], colors=CORES[int(lab) - 1], linewidths=0.9)
    for c, t in enumerate(("TC", "máscara", "overlay (contornos sobre a TC)")):
        ax[row, c].set_title(f"{t}\n{nome}" if c == 0 else t, fontsize=9)
        ax[row, c].axis("off")
fig.legend(handles=[Patch(color=c, label=f"{i + 1}  {n}") for i, (c, n) in enumerate(zip(CORES, NOMES))], loc="lower center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(out, dpi=110)
