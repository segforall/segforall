"""Dice e HD95 por rotulo e por caso, resumo com IC95 e veredito pelos criterios congelados. So le.

HD95 em milimetros nos volumes 3D e em pixels no 2D.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from .metrics import bootstrap_ci, dice, hd95

NAN = float("nan")


def _ler(path: Path) -> tuple[np.ndarray, tuple]:
    if path.name.lower().endswith((".png", ".tif", ".tiff")):
        a = np.array(Image.open(path))
        return a, (1.0,) * a.ndim
    im = sitk.ReadImage(str(path))
    a, esp = sitk.GetArrayFromImage(im), im.GetSpacing()[::-1]
    # 2D guardado como 1xHxW: sem tirar o eixo, a erosao apaga a fatia e a "superficie" vira a mascara toda
    manter = [i for i, n in enumerate(a.shape) if n > 1]
    return a.reshape([a.shape[i] for i in manter]), tuple(esp[i] for i in manter)


def evaluate(pred_dir: Path, gt_dir: Path, ids: list[str], labels: dict[str, int], ending: str) -> list[dict]:
    if "ignore" in labels:
        raise ValueError("rotulo 'ignore' nao e atendido")
    if not ids:
        raise ValueError("nenhum caso para avaliar")
    faltam = [c for c in ids if not (Path(pred_dir) / f"{c}{ending}").is_file()]
    if faltam:
        raise ValueError(f"previsao ausente para {len(faltam)} caso(s): {faltam[:5]}")
    numeros = {n: v for n, v in labels.items() if v}
    rows = []
    for cid in ids:
        gt, espacamento = _ler(Path(gt_dir) / f"{cid}{ending}")
        pred, _ = _ler(Path(pred_dir) / f"{cid}{ending}")
        if pred.shape != gt.shape:
            raise ValueError(f"{cid}: previsao e referencia de tamanhos diferentes")
        for nome, v in numeros.items():
            ref = gt == v
            rows.append({"caso": cid, "rotulo": nome, "numero": v, "dice": dice(pred, gt, v),
                         "hd95": hd95(pred, gt, v, espacamento), "voxels_ref": int(ref.sum()),
                         "trocados": {o: int((pred[ref] == o).sum()) for o in numeros.values() if o != v}})
    return rows


def _media(valores) -> float:
    v = [x for x in valores if not math.isnan(x)]
    return float(np.mean(v)) if v else NAN


def summarize(rows: list[dict], pairs=()) -> dict:
    casos = {}
    for r in rows:
        casos.setdefault(r["caso"], []).append(r["dice"])
    por_caso = {c: _media(v) for c, v in casos.items()}
    com_rotulo = {c: v for c, v in por_caso.items() if not math.isnan(v)}
    por_rotulo = {}
    for nome in dict.fromkeys(r["rotulo"] for r in rows):
        r_ = [r for r in rows if r["rotulo"] == nome]
        d = [r["dice"] for r in r_]
        ausentes = sum(math.isnan(x) for x in d)
        por_rotulo[nome] = {"dice": _media(d), "ic95": bootstrap_ci(d), "hd95": _media(r["hd95"] for r in r_), "ausentes": ausentes,
                            "sem_hd95": sum(math.isnan(r["hd95"]) for r in r_) - ausentes}
    out = {"dice": _media(com_rotulo.values()), "ic95": bootstrap_ci(list(com_rotulo.values())), "n_casos": len(casos),
           "casos_sem_rotulo": len(casos) - len(com_rotulo), "por_rotulo": por_rotulo,
           "piores": sorted(com_rotulo, key=com_rotulo.get)[:5]}
    if pairs:
        trocados = total = 0
        for par in pairs:
            for a, b in (par, par[::-1]):
                for r in rows:
                    if r["numero"] == a:
                        trocados += r["trocados"].get(b, 0)
                        total += r["voxels_ref"]
        out["troca_lados"] = trocados / total if total else NAN
    return out


def verdict(test: dict, cv_dice: float, criteria: dict) -> tuple[bool, list[str]]:
    """(todos atendidos, uma linha por criterio). Criterio que nao pode ser calculado NAO e atendido."""
    dice_teste = test.get("dice", NAN)
    contas = []
    if "test_dice_min" in criteria:
        contas.append((f"Dice de teste >= {criteria['test_dice_min']}", dice_teste, dice_teste >= criteria["test_dice_min"]))
    if "gap_max_dice_vs_cv" in criteria:
        minimo = cv_dice - criteria["gap_max_dice_vs_cv"]
        contas.append((f"Dice de teste >= CV {cv_dice:.4f} - {criteria['gap_max_dice_vs_cv']}", dice_teste, dice_teste >= minimo))
    if "side_swap_max" in criteria:
        troca = test.get("troca_lados", NAN)
        contas.append((f"voxels no lado oposto <= {criteria['side_swap_max']}", troca, troca <= criteria["side_swap_max"]))
    if not contas:
        raise ValueError("nenhum criterio para avaliar")
    linhas = [f"{texto}: {valor:.4f} -> {'ok' if ok else 'NAO ATENDE'}" for texto, valor, ok in contas]
    return all(ok for _, _, ok in contas), linhas


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
