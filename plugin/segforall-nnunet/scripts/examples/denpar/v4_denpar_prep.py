"""DenPAR (periapical 2D) -> nnU-Net v2: Testing oficial vira teste; Training+Validation viram 5 folds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from v4_common.split import make_folds

LABELS = {"background": 0, "tooth": 1}
SPLITS = {"Training": "Tr", "Validation": "Tr", "Testing": "Ts"}  # ordem importa: treino antes do teste


class DatasetError(Exception):
    pass


def case_id(stem: str) -> str:
    return f"DenPAR_{int(stem):04d}"


def load_mask(path: Path) -> np.ndarray:
    """Mascara 0/255 (RGBA ok: convert('L') descarta o alfa) -> uint8 0/1."""
    im = Image.open(path)
    if im.mode == "RGBA" and np.array(im.getchannel("A")).min() < 255:
        raise DatasetError(f"{Path(path).name}: canal alfa abaixo de 255 (mascara com transparencia); o alfa nao pode ser descartado")
    arr = np.array(im.convert("L"))
    bad = set(np.unique(arr).tolist()) - {0, 255}
    if bad:
        raise DatasetError(f"{Path(path).name}: valores invalidos {sorted(bad)} (esperado so 0 e 255)")
    return (arr == 255).astype(np.uint8)


def _hash(img: Image.Image) -> str:
    a = np.array(img)
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def find_duplicates(src: Path) -> dict[str, str]:
    """{id removido: id mantido} para imagens de pixels identicos. Mantem a copia do teste; senao, a de menor id.
    O teste oficial nunca perde imagens: so as copias do lado do treino saem."""
    groups: dict[str, list[tuple[bool, int, str]]] = {}
    for split in SPLITS:
        for img_path in sorted((Path(src) / split / "Images").glob("*.jpg"), key=lambda p: int(p.stem)):
            h = _hash(Image.open(img_path).convert("L"))
            groups.setdefault(h, []).append((split == "Testing", int(img_path.stem), case_id(img_path.stem)))
    removed: dict[str, str] = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        keep = next((x for x in g if x[0]), None) or min(g, key=lambda x: x[1])
        removed.update({x[2]: keep[2] for x in g if x is not keep and not x[0]})
    return removed


def convert(src: Path, out: Path, removed_ids: frozenset[str] | set[str] = frozenset()) -> dict[str, list[str]]:
    src, out = Path(src), Path(out)
    if out.exists() and any(out.rglob("*.png")):
        raise DatasetError(f"{out} nao vazia: apague antes de converter (evita misturar execucoes)")
    ids: dict[str, list[str]] = {s: [] for s in SPLITS}
    train_hashes: dict[str, str] = {}
    for split, suffix in SPLITS.items():
        (out / f"images{suffix}").mkdir(parents=True, exist_ok=True)
        (out / f"labels{suffix}").mkdir(parents=True, exist_ok=True)
        for img_path in sorted((src / split / "Images").glob("*.jpg"), key=lambda p: int(p.stem)):
            mask_path = src / split / "Masks (Radiograph-wise)" / f"{img_path.stem}.png"
            if not mask_path.exists():
                raise DatasetError(f"{split}/{img_path.stem}: mascara ausente")
            img = Image.open(img_path).convert("L")
            mask = load_mask(mask_path)
            if img.size[::-1] != mask.shape:
                raise DatasetError(f"{split}/{img_path.stem}: imagem {img.size[::-1]} != mascara {mask.shape}")
            cid, h = case_id(img_path.stem), _hash(img)
            if cid in removed_ids:
                continue
            if suffix == "Tr":
                if h in train_hashes:
                    raise DatasetError(f"{cid}: imagem de treino identica a {train_hashes[h]} (vazaria entre folds)")
                train_hashes[h] = cid
            elif h in train_hashes:
                raise DatasetError(f"{cid}: imagem de teste identica a {train_hashes[h]} do treino")
            img.save(out / f"images{suffix}" / f"{cid}_0000.png")
            Image.fromarray(mask).save(out / f"labels{suffix}" / f"{cid}.png")
            ids[split].append(cid)
    train_ids = ids["Training"] + ids["Validation"]
    meta = {"channel_names": {"0": "xray"}, "labels": LABELS, "numTraining": len(train_ids), "file_ending": ".png"}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "splits_final.json").write_text(json.dumps(make_folds(train_ids), indent=2) + "\n")
    return ids
