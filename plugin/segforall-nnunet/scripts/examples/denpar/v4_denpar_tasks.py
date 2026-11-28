"""DenPAR: rotulos de nivel osseo, instancias dos dentes e pontos-chave (CEJ e apice) para o nnU-Net."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from v4_denpar_prep import DatasetError, case_id

TAREFAS: dict[str, dict] = {
    "nivel_osseo": {"dataset_id": 103, "dataset_name": "Dataset103_DenPAR_Bone",
                    "labels": {"background": 0, "bone_line": 1}},
    "instancias": {"dataset_id": 104, "dataset_name": "Dataset104_DenPAR_Instance",
                   "labels": {"background": 0, "tooth_interior": 1, "tooth_boundary": 2}},
    "pontos": {"dataset_id": 105, "dataset_name": "Dataset105_DenPAR_Keypoints",
               "labels": {"background": 0, "cej": 1, "apex": 2}},
}
SPLIT_DIRS = ("Training", "Validation", "Testing")


def rasterize_bone_lines(json_path: Path, shape: tuple[int, int], width: int = 3) -> np.ndarray:
    """Polilinhas [x, y] viram linhas de `width` px (shape = (altura, largura)); fora da imagem e cortado."""
    h, w = shape
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for line in json.loads(Path(json_path).read_text()).get("Bone_Lines") or []:
        pts = [(float(x), float(y)) for x, y in line]
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=1)
        elif pts:
            draw.line(pts, fill=1, width=width, joint="curve")
    return np.array(img, dtype=np.uint8)


def keypoint_label(json_path: Path, shape: tuple[int, int], radius: int = 6) -> np.ndarray:
    """CEJ vira disco com rotulo 1 e apice com rotulo 2 (raio em px); pontos fora da imagem sao cortados."""
    h, w = shape
    lab = np.zeros(shape, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    data = json.loads(Path(json_path).read_text())
    for cls, key in ((1, "CEJ_Points"), (2, "Apex_Points")):
        for x, y in data.get(key) or []:
            lab[(xx - x) ** 2 + (yy - y) ** 2 <= radius**2] = cls
    return lab


def instance_label(mask_paths: list[Path], shape: tuple[int, int], erode: int = 2) -> np.ndarray:
    """0 fundo, 1 interior do dente (erodido e sem as areas de outros dentes), 2 resto do dente (borda e sobreposicoes)."""
    masks = []
    for p in mask_paths:
        m = np.array(Image.open(p).convert("L")) > 0
        if m.shape != tuple(shape):
            raise DatasetError(f"{Path(p).name}: mascara {m.shape} != imagem {tuple(shape)}")
        masks.append(m)
    lab = np.zeros(shape, dtype=np.uint8)
    if not masks:
        return lab
    union = np.any(masks, axis=0)
    lab[union] = 2
    for i, m in enumerate(masks):
        rest = [x for j, x in enumerate(masks) if j != i]
        others = np.any(rest, axis=0) if rest else np.zeros(shape, dtype=bool)
        inner = ndimage.binary_erosion(m, iterations=erode) & ~others
        parts, k = ndimage.label(inner)
        if k > 1:  # partes finas (raizes estreitas) quebram o interior: fica so o maior pedaco; o resto continua classe 2
            inner = parts == 1 + int(np.argmax(ndimage.sum(inner, parts, range(1, k + 1))))
        lab[inner] = 1
    return lab


def _find(src: Path, n: int, sub: str, ext: str) -> tuple[str, Path]:
    for split in SPLIT_DIRS:
        p = Path(src) / split / sub / f"{n}{ext}"
        if p.exists():
            return split, p
    raise DatasetError(f"{sub}/{n}{ext}: nao encontrado em Training, Validation nem Testing")


def find_split(src: Path, n: int) -> str:
    """Pasta oficial (Training, Validation ou Testing) que contem a radiografia n."""
    return _find(src, n, "Images", ".jpg")[0]


def convert_task(src: Path, out: Path, removed_ids: set[str], tarefa: str, frozen: Path) -> dict[str, list[str]]:
    """Mesmas imagens e mesmo split congelado dos dentes; so os rotulos mudam conforme a tarefa."""
    if tarefa not in TAREFAS:
        raise DatasetError(f"tarefa desconhecida: {tarefa} (use {sorted(TAREFAS)})")
    src, out = Path(src), Path(out)
    if out.exists() and any(out.rglob("*.png")):
        raise DatasetError(f"{out} nao vazia: apague antes de converter (evita misturar execucoes)")
    fz = json.loads(Path(frozen).read_text())
    test = sorted(fz["test"])
    train = sorted({c for f in fz["folds"] for c in f["val"]})
    clash = sorted(set(removed_ids) & set(train + test))
    if clash:
        raise DatasetError(f"ids removidos presentes no arquivo congelado: {clash}")
    cfg = TAREFAS[tarefa]
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for suffix, ids in (("Tr", train), ("Ts", test)):
        for cid in ids:
            n = int(cid.split("_")[1])
            split, img_path = _find(src, n, "Images", ".jpg")
            img = Image.open(img_path).convert("L")
            shape = (img.size[1], img.size[0])
            if tarefa == "nivel_osseo":
                lab = rasterize_bone_lines(_find(src, n, "Bone Level Annotations", ".json")[1], shape)
            elif tarefa == "pontos":
                lab = keypoint_label(_find(src, n, "Key Points Annotations", ".json")[1], shape)
            else:
                lab = instance_label(sorted((src / split / "Masks (Tooth-wise)" / str(n)).glob("*.png")), shape)
            img.save(out / f"images{suffix}" / f"{cid}_0000.png")
            Image.fromarray(lab).save(out / f"labels{suffix}" / f"{cid}.png")
    meta = {"channel_names": {"0": "xray"}, "labels": cfg["labels"], "numTraining": len(train), "file_ending": ".png"}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "splits_final.json").write_text(json.dumps(fz["folds"], indent=2) + "\n")
    return {"train": train, "test": test}
