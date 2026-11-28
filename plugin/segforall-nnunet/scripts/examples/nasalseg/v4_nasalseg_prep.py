"""NasalSeg (NRRD) -> nnU-Net v2: treino em imagesTr/labelsTr, teste em imagesTs/labelsTs, verificacoes."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CLASS_LABELS: dict[str, int] = {
    "background": 0,
    "maxillary_sinus_right": 1,
    "maxillary_sinus_left": 2,
    "nasal_cavity_right": 3,
    "nasal_cavity_left": 4,
    "nasopharynx": 5,
}
HEADER_WARN_MM = 1.0


class DatasetError(Exception):
    pass


def case_id(n: int) -> str:
    return f"NasalSeg_{n:04d}"


def _number(path: Path) -> int:
    return int(re.match(r"P(\d+)_img", path.name).group(1))


def _header_gap(img: sitk.Image, seg: sitk.Image) -> float:
    return max(
        float(np.max(np.abs(np.subtract(getattr(img, f"Get{a}")(), getattr(seg, f"Get{a}")()))))
        for a in ("Origin", "Spacing")
    )


def convert_dataset(src_dir: Path, dataset_dir: Path, removed_ids: set[str], test_ids: set[str]) -> dict[str, list[str]]:
    src_dir, dataset_dir = Path(src_dir), Path(dataset_dir)
    if dataset_dir.exists() and any(dataset_dir.rglob("*.nii.gz")):
        raise DatasetError(f"{dataset_dir} nao vazia: apague antes de converter (evita misturar execucoes)")
    sources = {case_id(_number(p)): p for p in sorted((src_dir / "images").glob("P*_img.nrrd"))}
    bad = sorted(set(test_ids) - (set(sources) - set(removed_ids)))
    if bad:
        raise DatasetError(f"ids de teste ausentes ou removidos: {bad}")
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)
    got: dict[str, list[str]] = {"train": [], "test": []}
    valid = set(CLASS_LABELS.values())
    for cid, img_path in sources.items():
        if cid in removed_ids:
            continue
        n = _number(img_path)
        img = sitk.ReadImage(str(img_path))
        seg_name = f"P{n:03d}_seg.nrrd"
        raw = sitk.ReadImage(str(src_dir / "labels" / seg_name))
        extra = set(np.unique(sitk.GetArrayViewFromImage(raw)).tolist()) - valid
        if extra:  # checar antes do Cast: uint8 faria 261 virar 5 sem aviso
            raise DatasetError(f"{cid} ({seg_name}): rotulos invalidos {sorted(extra)}")
        seg = sitk.Cast(raw, sitk.sitkUInt8)
        if img.GetSize() != seg.GetSize():
            raise DatasetError(f"{cid} ({img_path.name} x {seg_name}): tamanho da imagem {img.GetSize()} != mascara {seg.GetSize()}")
        gap = _header_gap(img, seg)
        if gap > HEADER_WARN_MM:
            print(f"AVISO {cid}: cabecalho da mascara diferia da imagem em {gap:.2f} mm; copiado da imagem")
        if float(np.max(np.abs(np.subtract(img.GetDirection(), seg.GetDirection())))) > 1e-3:
            print(f"AVISO {cid}: direcao da mascara diferia da imagem; copiada da imagem")
        seg.CopyInformation(img)
        suffix, key = ("Ts", "test") if cid in test_ids else ("Tr", "train")
        sitk.WriteImage(img, str(dataset_dir / f"images{suffix}" / f"{cid}_0000.nii.gz"))
        sitk.WriteImage(seg, str(dataset_dir / f"labels{suffix}" / f"{cid}.nii.gz"))
        got[key].append(cid)
    return got


def _hash(img: sitk.Image) -> str:
    return hashlib.sha256(sitk.GetArrayViewFromImage(img).tobytes()).hexdigest()


def check_dataset(dataset_dir: Path, n_train: int, n_test: int) -> None:
    d = Path(dataset_dir)
    errors, seen = [], {}
    valid = set(CLASS_LABELS.values())
    for suffix, expected in (("Tr", n_train), ("Ts", n_test)):
        images = sorted((d / f"images{suffix}").glob("*_0000.nii.gz"))
        labels = sorted((d / f"labels{suffix}").glob("*.nii.gz"))
        if len(images) != expected or len(labels) != expected:
            errors.append(f"contagem {suffix}: esperado {expected}, imagens={len(images)}, mascaras={len(labels)}")
            continue
        for img_path in images:
            cid = img_path.name.removesuffix("_0000.nii.gz")
            lab_path = d / f"labels{suffix}" / f"{cid}.nii.gz"
            if not lab_path.exists():
                errors.append(f"{cid}: mascara ausente")
                continue
            img, lab = sitk.ReadImage(str(img_path)), sitk.ReadImage(str(lab_path))
            if img.GetSize() != lab.GetSize():
                errors.append(f"{cid}: tamanho {img.GetSize()} != {lab.GetSize()}")
            extra = set(np.unique(sitk.GetArrayViewFromImage(lab)).tolist()) - valid
            if extra:
                errors.append(f"{cid}: rotulos invalidos {sorted(extra)}")
            h = _hash(img)
            if h in seen:
                errors.append(f"{cid}: imagem identica a {seen[h]}")
            seen.setdefault(h, cid)
    if errors:
        raise DatasetError("; ".join(errors))


def write_dataset_json(dataset_dir: Path, n_training: int) -> None:
    meta = {
        "channel_names": {"0": "CT"},
        "labels": CLASS_LABELS,
        "numTraining": n_training,
        "file_ending": ".nii.gz",
    }
    (Path(dataset_dir) / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
