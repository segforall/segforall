"""Inspetor de dataset (fase 2 da skill): relata, nunca corrige, o que pode estragar a divisao e o treino.

Entrada: pasta de imagens e pasta de mascaras (2D png/jpg/tif ou 3D nii/nii.gz/nrrd/mha). Imagens podem ter o sufixo _0000 do nnU-Net.
Uso: python -m v4_common.inspect_dataset imagens/ mascaras/ [--dataset-json dataset.json] [--out relatorio.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

EXTS = (".nii.gz", ".nii", ".nrrd", ".mha", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
EXTS_2D = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
HEADER_WARN_MM = 1.0
VOLUME_RATIO = 0.05  # shortcut: limite fixo de 20x em volume; afrouxar se o dataset tiver estruturas muito variaveis
MAX_LABELS = 32  # shortcut: acima disso a "mascara" quase certamente e uma imagem; ajustar se houver datasets com mais classes


def _split_name(name: str) -> tuple[str, str]:
    for e in EXTS:
        if name.lower().endswith(e):
            return name[: -len(e)], e
    return name, ""


def _index(folder: Path, channel_suffix: str = "") -> dict[str, Path]:
    out = {}
    for p in sorted(Path(folder).iterdir()):
        stem, ext = _split_name(p.name)
        if ext and not p.name.startswith("."):  # "._x" e lixo do macOS
            out[stem.removesuffix(channel_suffix)] = p
    return out


def _read(path: Path):
    """(array, tamanho, cabecalho 3D ou None, alfa_ok)."""
    if path.suffix.lower() in EXTS_2D:
        im = Image.open(path)
        alpha_ok = not (im.mode == "RGBA" and np.array(im.getchannel("A")).min() < 255)
        arr = np.array(im.convert("L"))
        return arr, arr.shape, None, alpha_ok
    im = sitk.ReadImage(str(path))
    head = {"origin": im.GetOrigin(), "spacing": im.GetSpacing(), "direction": im.GetDirection()}
    return sitk.GetArrayFromImage(im), im.GetSize()[::-1], head, True


def _hash(arr: np.ndarray) -> str:
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def misalignments(img: np.ndarray, mask: np.ndarray, margin: float = 1.5, shift_margin: float = 2.0, reach: int = 3, max_side: int = 64) -> list[str]:
    """Transformacoes da mascara (inversao de eixo, troca de dois eixos, deslocamento) que a poem mais em contraste com a imagem
    do que o alinhamento por indice. Contraste = |media dentro - media fora| / desvio da imagem, em volume reduzido (lado <= max_side).
    Margens medidas em dados limpos (MSD Hippocampus, NasalSeg): 1.5 para inversao/troca, 2.0 para deslocamento (volumes pequenos dao ate 2.2 por ruido de borda).
    shortcut: deslocamento so ate `reach` voxels reduzidos por eixo, sem rotacao, e so os grandes (~10 voxels); maiores ou menores nao aparecem como achado."""
    step = max(1, -(-max(img.shape) // max_side))
    img = img[::step, ::step, ::step].astype(np.float32)
    m = (mask != 0)[::step, ::step, ::step]
    sd = float(img.std()) or 1.0

    def contrast(k):
        return abs(float(img[k].mean()) - float(img[~k].mean())) / sd if k.any() and (~k).any() else 0.0

    base, out = contrast(m), []
    out += [f"inversao_eixo{ax}" for ax in range(3) if contrast(np.flip(m, ax)) > margin * base]
    out += [f"troca_eixos{a}{b}" for a, b in ((0, 1), (0, 2), (1, 2)) if m.shape[a] == m.shape[b] and contrast(m.swapaxes(a, b)) > margin * base]
    best = max(((contrast(np.roll(m, d, (0, 1, 2))), d) for d in product(range(-reach, reach + 1), repeat=3) if any(d)), key=lambda t: t[0])
    if best[0] > shift_margin * base:
        out.append("deslocamento" + str(tuple(int(x) * step for x in best[1])))
    return out


def label_side_offsets(mask: np.ndarray) -> dict[int, float]:
    """Centroide de cada rotulo no eixo x (ultimo) relativo ao centroide de todo o primeiro plano do caso, em fracao da largura.
    Assim nao supoe a anatomia centrada na imagem."""
    xs, lab = np.nonzero(mask)[-1], mask[np.nonzero(mask)]
    return {int(v): float((xs[lab == v].mean() - xs.mean()) / mask.shape[-1]) for v in np.unique(lab)}


def lateral_labels(offsets_per_case: list[dict[int, float]], min_offset: float = 0.03, consistency: float = 0.9) -> dict[int, float]:
    """Rotulos cujo centroide fica do mesmo lado do centro em >= 90% dos casos e com desvio medio >= 0.03: candidatos a codificar lado.
    shortcut: com so dois rotulos em posicao x diferente o sinal oposto e inevitavel; ler como pergunta e nao como veredito."""
    out = {}
    for lab in {k for o in offsets_per_case for k in o}:
        v = [o[lab] for o in offsets_per_case if lab in o]
        side = np.sign(np.mean(v))
        if side and abs(np.mean(v)) >= min_offset and np.mean([x * side > 0 for x in v]) >= consistency:
            out[lab] = round(float(np.mean(v)), 3)
    return out


def declared_from_json(path: Path) -> dict[str, int]:
    """Rotulos do dataset.json nos dois formatos: nnU-Net v2 {nome: int} e MSD {"0": nome}."""
    labels = json.loads(Path(path).read_text())["labels"]
    return {str(v): int(v) if isinstance(v, int) else int(k) for k, v in labels.items() if isinstance(v, int) or str(k).isdigit()}


def inspect_dataset(images_dir: Path, labels_dir: Path, declared_labels: dict | None = None, image_suffix: str = "_0000", label_suffix: str = "") -> dict:
    imgs, labs = _index(images_dir, image_suffix), _index(labels_dir, label_suffix)
    findings: list[dict] = []

    def add(level, code, msg, ids=None, **extra):
        findings.append({"level": level, "code": code, "msg": msg, "ids": sorted(ids) if ids else [], **extra})

    miss_mask, miss_img = sorted(set(imgs) - set(labs)), sorted(set(labs) - set(imgs))
    if miss_mask:
        add("erro", "mascara_ausente", "imagem sem mascara", miss_mask)
    if miss_img:
        add("erro", "imagem_ausente", "mascara sem imagem", miss_img)

    hashes, present, per_mask_values = defaultdict(list), set(), {}
    size_bad, head_bad, alpha_bad, empty, spacings, flipped = [], [], [], [], defaultdict(list), {}
    offsets, counts = {}, {}
    for cid in sorted(set(imgs) & set(labs)):
        ia, isize, ihead, _ = _read(imgs[cid])
        la, lsize, lhead, alpha_ok = _read(labs[cid])
        hashes[_hash(ia)].append(cid)
        if isize != lsize:
            size_bad.append(cid)
        if not alpha_ok:
            alpha_bad.append(cid)
        vals = set(np.unique(la).tolist())
        per_mask_values[cid] = vals
        present |= vals
        if not (la != 0).any():
            empty.append(cid)
        if (la != 0).any():
            offsets[cid] = label_side_offsets(la)
            counts[cid] = {int(v): int(c) for v, c in zip(*np.unique(la[la != 0], return_counts=True))}
        if ihead and isize == lsize and ia.ndim == 3 and (la != 0).any():
            ax = misalignments(ia, la)
            if ax:
                flipped[cid] = ax
        if ihead:
            spacings[tuple(round(s, 3) for s in ihead["spacing"])].append(cid)
            if lhead and (
                max(np.abs(np.subtract(ihead["origin"], lhead["origin"])).max(), np.abs(np.subtract(ihead["spacing"], lhead["spacing"])).max())
                > HEADER_WARN_MM
                or np.abs(np.subtract(ihead["direction"], lhead["direction"])).max() > 1e-3
            ):
                head_bad.append(cid)

    for ids in hashes.values():
        if len(ids) > 1:
            add("erro", "duplicados", "imagens identicas (vazam se cairem em folds diferentes)", ids)
    if size_bad:
        add("erro", "tamanho_diferente", "tamanho da imagem != mascara", size_bad)
    if alpha_bad:
        add("erro", "mascara_com_alfa", "mascara RGBA com transparencia (o alfa nao pode ser descartado)", alpha_bad)
    if declared_labels is not None:
        extra_vals = present - set(declared_labels.values())
        if extra_vals:
            bad = [c for c, v in per_mask_values.items() if v & extra_vals]
            add("erro", "rotulos_nao_declarados", f"valores {sorted(extra_vals)} fora do dataset.json", bad, values=sorted(extra_vals))
    elif sorted(present) != list(range(len(present))):
        add("aviso", "rotulos_nao_consecutivos", f"valores presentes {sorted(present)}; esperado 0..N (mascara 0/255?)")
    imagey = [c for c, v in per_mask_values.items() if len(v) > MAX_LABELS]
    if imagey:
        add("erro", "mascara_parece_imagem", f"mascara com mais de {MAX_LABELS} valores distintos: provavelmente a imagem recortada, nao rotulos; derive a mascara antes de treinar", imagey)
    if empty:
        add("aviso", "mascara_vazia", "mascara sem nenhum voxel/pixel de primeiro plano", empty)
    if head_bad:
        add("aviso", "cabecalho_diferente", f"origem/espacamento/direcao da mascara difere da imagem (> {HEADER_WARN_MM} mm); medir o alinhamento antes de corrigir", head_bad)
    if imagey:  # com tons de cinza no lugar de rotulos, volume e lado por rotulo nao significam nada
        counts, offsets = {}, {}
    for lab in sorted({k for c in counts.values() for k in c}):
        have = {cid: c[lab] for cid, c in counts.items() if lab in c}
        if len(counts) >= 5 and len(have) >= 0.9 * len(counts):
            med = float(np.median(list(have.values())))
            odd = [cid for cid in counts if not med * VOLUME_RATIO < have.get(cid, 0) < med / VOLUME_RATIO]
            if odd:
                add("aviso", "volume_atipico", f"rotulo {lab}: volume menos de {VOLUME_RATIO:.0%} ou mais de {1 / VOLUME_RATIO:.0f}x a mediana ({med:.0f}); anotacao incompleta ou erro?", odd, label=lab, volumes={c: have.get(c, 0) for c in odd})
    lat = {k: v for k, v in lateral_labels(list(offsets.values())).items() if k != 0}
    if len(lat) >= 2 and min(lat.values()) < 0 < max(lat.values()):
        swapped = sorted(cid for cid, o in offsets.items() if any(l in o and o[l] * lat[l] <= 0 for l in lat))
        if swapped:
            add("aviso", "lado_trocado", "rotulo lateral com o centroide do lado oposto ao da maioria dos casos: lados trocados na anotacao?", swapped)
        add("aviso", "rotulos_laterais", "rotulos que ficam sempre de um lado, com lados opostos: confirme se codificam esquerda/direita (decide o espelhamento, fase 4)", None, offsets=dict(sorted(lat.items())))
    if flipped:
        add("aviso", "alinhamento_suspeito", "a mascara transformada (inversao ou troca de eixos, deslocamento; eixos 0=z,1=y,2=x) tem mais contraste com a imagem que o alinhamento por indice; olhe o caso e confirme antes de corrigir", flipped, axes={k: v for k, v in sorted(flipped.items())})
    if len(spacings) > 1:
        add("aviso", "espacamento_heterogeneo", "espacamento varia entre casos", None, counts={str(k): len(v) for k, v in spacings.items()})
    return {"n_cases": len(set(imgs) & set(labs)), "labels_present": sorted(present), "findings": findings}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--dataset-json")
    ap.add_argument("--out")
    ap.add_argument("--image-suffix", default="_0000", help="tirado do nome da imagem para parear (ex.: _img)")
    ap.add_argument("--label-suffix", default="", help="tirado do nome da mascara para parear (ex.: _seg)")
    a = ap.parse_args(argv)
    declared = declared_from_json(a.dataset_json) if a.dataset_json else None
    r = inspect_dataset(Path(a.images), Path(a.labels), declared, a.image_suffix, a.label_suffix)
    print(f"{r['n_cases']} casos; rotulos presentes {r['labels_present']}")
    for f in r["findings"]:
        ids = f" [{', '.join(f['ids'][:8])}{'...' if len(f['ids']) > 8 else ''}]" if f["ids"] else ""
        print(f"[{f['level'].upper()}] {f['code']}: {f['msg']}{ids}")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    return 1 if any(f["level"] == "erro" for f in r["findings"]) else 0


if __name__ == "__main__":
    sys.exit(main())
