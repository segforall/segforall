"""Mandibula em panoramica (Mendeley hxt48yk462) -> nnU-Net v2 2D.

As pastas Segmentation1/2 (um dentista cada) NAO sao mascaras: sao a radiografia recortada na mandibula, com fundo constante
(0 em quase todos, outro valor em 19 casos). A mascara e derivada: fundo = valor mais frequente, buracos preenchidos, maior componente.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from v4_common.split import make_folds

LABELS = {"background": 0, "mandible": 1}
REFERENCE, SECOND = "Segmentation1", "Segmentation2"


class DatasetError(Exception):
    pass


def case_id(n: int) -> str:
    return f"Mandible_{n:04d}"


def derive_mask(cut: np.ndarray) -> np.ndarray:
    bg = np.bincount(cut.ravel()).argmax()
    filled = ndi.binary_fill_holes(cut != bg)  # pixel real com o valor do fundo dentro da mandibula
    lab, n = ndi.label(filled)
    if n > 1:
        filled = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return filled.astype(np.uint8)


def _numbers(src: Path) -> list[int]:
    return sorted(int(re.fullmatch(r"(\d+)\.png", p.name).group(1)) for p in (Path(src) / "Images").glob("*.png"))


def _hash(a: np.ndarray) -> str:
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def find_duplicates(src: Path) -> dict[str, str]:
    """{id removido: id mantido} para radiografias identicas; mantem a de menor numero."""
    groups: dict[str, list[int]] = {}
    for n in _numbers(src):
        groups.setdefault(_hash(np.array(Image.open(Path(src) / "Images" / f"{n}.png").convert("L"))), []).append(n)
    return {case_id(n): case_id(g[0]) for g in groups.values() for n in g[1:]}


def removed_ids(src: Path) -> set[str]:
    """Duplicata (mantem a de menor numero) e caso 109 (anotacao 10 px mais alta que a imagem; ver OBJETIVO.md, decisoes 2 e 3)."""
    return set(find_duplicates(src)) | {case_id(109)}


def convert(src: Path, out: Path, removed_ids: set[str], test_ids: set[str]) -> dict[str, list[str]]:
    src, out = Path(src), Path(out)
    if out.exists() and any(out.rglob("*.png")):
        raise DatasetError(f"{out} nao vazia: apague antes de converter (evita misturar execucoes)")
    nums = {case_id(n): n for n in _numbers(src)}
    bad = sorted(set(test_ids) - (set(nums) - set(removed_ids)))
    if bad:
        raise DatasetError(f"ids de teste ausentes ou removidos: {bad}")
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs", "annotator2"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    got: dict[str, list[str]] = {"train": [], "test": []}
    seen: dict[str, str] = {}
    for cid, n in nums.items():
        if cid in removed_ids:
            continue
        img = np.array(Image.open(src / "Images" / f"{n}.png").convert("L"))
        ref = np.array(Image.open(src / REFERENCE / f"{n}.png").convert("L"))
        if img.shape != ref.shape:
            raise DatasetError(f"{cid}: tamanho da imagem {img.shape} != anotacao {ref.shape}")
        h = _hash(img)
        if h in seen:
            raise DatasetError(f"{cid}: imagem identica a {seen[h]} (vazaria entre folds)")
        seen[h] = cid
        suffix, key = ("Ts", "test") if cid in test_ids else ("Tr", "train")
        Image.fromarray(img).save(out / f"images{suffix}" / f"{cid}_0000.png")
        Image.fromarray(derive_mask(ref)).save(out / f"labels{suffix}" / f"{cid}.png")
        if key == "test":  # segundo dentista, so para o teto inter-anotador no teste
            Image.fromarray(derive_mask(np.array(Image.open(src / SECOND / f"{n}.png").convert("L")))).save(out / "annotator2" / f"{cid}.png")
        got[key].append(cid)
    meta = {"channel_names": {"0": "xray"}, "labels": LABELS, "numTraining": len(got["train"]), "file_ending": ".png"}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "splits_final.json").write_text(json.dumps(make_folds(got["train"]), indent=2) + "\n")
    return got
