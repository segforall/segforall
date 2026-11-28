"""Diagnostico das instancias do DenPAR sobre previsoes ja feitas (sem GPU, sem retreinar).

Decide so com o CV: as variantes de extracao de instancias sao medidas nas previsoes fora da amostra
(fold_k/validation); o teste congelado nao entra aqui.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from v4_common.metrics_tasks import coco_mask_ap

VARIANTES = {
    "base": {"min_seed_area": 0, "min_area": 30},
    "semente_30": {"min_seed_area": 30, "min_area": 30},
    "semente_100": {"min_seed_area": 100, "min_area": 100},
    "semente_300": {"min_seed_area": 300, "min_area": 300},
    "semente_600": {"min_seed_area": 600, "min_area": 600},
    "erode1": {"min_seed_area": 0, "min_area": 30, "erode_seed": 1},
    "erode2": {"min_seed_area": 0, "min_area": 30, "erode_seed": 2},
    "erode3": {"min_seed_area": 0, "min_area": 30, "erode_seed": 3},
    "erode4": {"min_seed_area": 0, "min_area": 30, "erode_seed": 4},
    "erode3_semente_100": {"min_seed_area": 100, "min_area": 100, "erode_seed": 3},
    "erode4_semente_100": {"min_seed_area": 100, "min_area": 100, "erode_seed": 4},
}


def instances_variant(sem: np.ndarray, min_seed_area: int = 0, min_area: int = 30, erode_seed: int = 0) -> np.ndarray:
    """Como split_instances, com dois ajustes opcionais na semente: `erode_seed` erode o interior previsto antes de rotular
    (desfaz pontes finas entre dentes vizinhos; o dente volta inteiro por proximidade) e `min_seed_area` descarta
    fragmentos menores que isso (os pixels passam para a semente grande mais proxima)."""
    sem = np.asarray(sem)
    inner = sem == 1
    if erode_seed > 0:
        inner = ndimage.binary_erosion(inner, iterations=erode_seed)
    seeds, n = ndimage.label(inner)
    if n and min_seed_area > 0:
        area = ndimage.sum(seeds > 0, seeds, range(1, n + 1))
        small = np.isin(seeds, 1 + np.flatnonzero(area < min_seed_area))
        seeds = np.where(small, 0, seeds)
        n = int(len(np.unique(seeds)) - (1 if (seeds == 0).any() else 0))
    if n == 0:
        return np.zeros(sem.shape, dtype=np.int32)
    ids = np.unique(seeds[seeds > 0])
    mask = sem > 0
    idx = ndimage.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    nearest = seeds[tuple(idx)]
    comps, _ = ndimage.label(mask)
    keep = np.isin(comps, np.unique(comps[seeds > 0]))
    grown = np.where(mask & keep, nearest, 0)
    out = np.zeros(sem.shape, dtype=np.int32)
    k = 0
    for i in ids:
        region = grown == i
        if region.sum() >= min_area:
            k += 1
            out[region] = k
    return out


def _iou_matrix(gt: np.ndarray, inst: np.ndarray):
    ids = [i for i in np.unique(inst) if i > 0]
    inter = np.zeros((len(gt), len(ids)))
    iou = np.zeros_like(inter)
    cov_gt = np.zeros_like(inter)   # fracao do dente de referencia coberta pela previsao
    cov_pr = np.zeros_like(inter)   # fracao da previsao dentro do dente de referencia
    for j, i in enumerate(ids):
        p = inst == i
        for g in range(len(gt)):
            inter[g, j] = (gt[g] & p).sum()
            union = (gt[g] | p).sum()
            iou[g, j] = inter[g, j] / union if union else 0
            cov_gt[g, j] = inter[g, j] / max(gt[g].sum(), 1)
            cov_pr[g, j] = inter[g, j] / max(p.sum(), 1)
    return ids, iou, cov_gt, cov_pr


def classify_errors(gt: np.ndarray, inst: np.ndarray, frac: float = 0.3) -> dict[str, int]:
    """Onde se perde AP50 numa imagem. gt: pilha (N,H,W) binaria; inst: mapa de ids.
    gt_ok: dente de referencia com alguma previsao de IoU >= 0.5; gt_missed: sem sobreposicao nenhuma;
    merges: previsoes que cobrem >= frac de dois ou mais dentes; splits: dentes cobertos por >= frac por duas ou mais previsoes."""
    ids, iou, cov_gt, cov_pr = _iou_matrix(gt, inst)
    n_gt, n_pr = len(gt), len(ids)
    gt_ok = int((iou.max(axis=1) >= 0.5).sum()) if n_pr else 0
    pred_ok = int((iou.max(axis=0) >= 0.5).sum()) if n_gt and n_pr else 0
    gt_missed = int(((iou.max(axis=1) if n_pr else np.zeros(n_gt)) == 0).sum())
    merges = int(((cov_gt >= frac).sum(axis=0) >= 2).sum()) if n_gt and n_pr else 0
    splits = int(((cov_gt >= frac).sum(axis=1) >= 2).sum()) if n_gt and n_pr else 0
    return {"n_gt": n_gt, "n_pred": n_pr, "gt_ok": gt_ok, "gt_missed": gt_missed, "pred_ok": pred_ok,
            "pred_sem_dente": int((iou.max(axis=0) == 0).sum()) if n_gt and n_pr else n_pr,
            "merges": merges, "splits": splits}


def varrer(pred_dirs, src: Path, variantes: dict | None = None, com_ap: bool = True) -> pd.DataFrame:
    """Uma linha por variante: AP50/AP (COCO, score 1.0), contagens e tipos de erro somados sobre todas as imagens."""
    from PIL import Image
    from v4_denpar_tasks import find_split

    variantes = variantes or VARIANTES
    casos = []
    for d in pred_dirs:
        for p in sorted(Path(d).glob("*.png")):
            n = int(p.stem.split("_")[1])
            masks = sorted((Path(src) / find_split(src, n) / "Masks (Tooth-wise)" / str(n)).glob("mask*.png"))
            gt = np.stack([np.array(Image.open(m)) > 0 for m in masks])
            casos.append((gt, np.array(Image.open(p))))
    linhas = []
    for nome, kw in variantes.items():
        insts = [instances_variant(sem, **kw) for _, sem in casos]
        tot = pd.DataFrame([classify_errors(g, i) for (g, _), i in zip(casos, insts)]).sum()
        ap = coco_mask_ap([g for g, _ in casos], insts) if com_ap else {"AP50": float("nan"), "AP": float("nan")}
        linhas.append({"variante": nome, **kw, **ap, **{k: int(v) for k, v in tot.items()}})
    return pd.DataFrame(linhas)
