"""Metricas das tarefas extras do DenPAR: linhas finas (F1 com tolerancia), instancias (AP COCO) e pontos-chave."""
from __future__ import annotations

import contextlib
import io

import numpy as np
from scipy import ndimage


def tolerance_f1(pred: np.ndarray, gt: np.ndarray, tol: float = 3.0) -> dict[str, float]:
    """Precisao e revocacao com tolerancia em px: pixel previsto vale se esta a <= tol de um pixel de referencia (e vice-versa)."""
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    if not p.any() and not g.any():
        return {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    if not p.any() or not g.any():
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prec = float((ndimage.distance_transform_edt(~g)[p] <= tol).mean())
    rec = float((ndimage.distance_transform_edt(~p)[g] <= tol).mean())
    return {"precision": prec, "recall": rec, "f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)}


def split_instances(pred_semantic: np.ndarray, min_area: int = 30) -> np.ndarray:
    """Instancias = componentes da classe 1 (interior); cada pixel das classes 1 e 2 vai para a semente mais proxima.
    Regioes sem nenhuma semente sao descartadas; instancias com menos de `min_area` px tambem. Ids 1..N."""
    sem = np.asarray(pred_semantic)
    seeds, n = ndimage.label(sem == 1)
    if n == 0:
        return np.zeros(sem.shape, dtype=np.int32)
    mask = sem > 0
    idx = ndimage.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    nearest = seeds[tuple(idx)]
    comps, _ = ndimage.label(mask)
    keep = np.isin(comps, np.unique(comps[seeds > 0]))
    grown = np.where(mask & keep, nearest, 0)
    out = np.zeros(sem.shape, dtype=np.int32)
    k = 0
    for i in range(1, n + 1):
        region = grown == i
        if region.sum() >= min_area:
            k += 1
            out[region] = k
    return out


def _rles(inst: np.ndarray):
    """Mapa 2D de ids de instancia, ou pilha 3D (N, H, W) de mascaras binarias (permite instancias sobrepostas)."""
    from pycocotools import mask as mu

    if inst.ndim == 3:
        return [mu.encode(np.asfortranarray((m > 0).astype(np.uint8))) for m in inst if (m > 0).any()]
    return [mu.encode(np.asfortranarray((inst == i).astype(np.uint8))) for i in np.unique(inst) if i > 0]


def coco_mask_ap(gt: list[np.ndarray], pred: list[np.ndarray]) -> dict[str, float]:
    """AP50 e AP (IoU 0.50:0.95) de mascara no protocolo COCO; um mapa de ids de instancia por imagem; toda previsao com score 1.0."""
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    for img_id, (g, p) in enumerate(zip(gt, pred), start=1):
        images.append({"id": img_id, "height": int(g.shape[-2]), "width": int(g.shape[-1])})
        for rle in _rles(g):
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": 1, "segmentation": rle,
                         "area": float(mu.area(rle)), "bbox": mu.toBbox(rle).tolist(), "iscrowd": 0})
        for rle in _rles(p):
            dets.append({"image_id": img_id, "category_id": 1, "segmentation": rle, "score": 1.0})
    if not anns:
        return {"AP50": float("nan"), "AP": float("nan")}
    if not dets:
        return {"AP50": 0.0, "AP": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "tooth"}]}
        coco.createIndex()
        res = coco.loadRes(dets)
        ev = COCOeval(coco, res, "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"AP50": float(ev.stats[1]), "AP": float(ev.stats[0])}


def extract_points(pred_label: np.ndarray, cls: int, min_area: int = 10) -> np.ndarray:
    """Centroides (x, y) dos componentes conexos da classe `cls` com pelo menos `min_area` px."""
    comp, n = ndimage.label(np.asarray(pred_label) == cls)
    pts = []
    for i in range(1, n + 1):
        region = comp == i
        if region.sum() >= min_area:
            cy, cx = ndimage.center_of_mass(region)
            pts.append((cx, cy))
    return np.array(pts, dtype=float).reshape(-1, 2)


def match_points(pred: np.ndarray, gt: np.ndarray, radius: float = 10.0) -> dict[str, float]:
    """Pareamento guloso um a um por distancia crescente (empate: menor indice); so vale dentro de `radius`."""
    pred, gt = np.asarray(pred, dtype=float).reshape(-1, 2), np.asarray(gt, dtype=float).reshape(-1, 2)
    pairs = sorted((float(np.hypot(*(p - g))), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt))
    used_p, used_g, errs = set(), set(), []
    for d, i, j in pairs:
        if d <= radius and i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            errs.append(d)
    tp = len(errs)
    return {"tp": tp, "fp": len(pred) - tp, "fn": len(gt) - tp, "mean_error": float(np.mean(errs)) if errs else float("nan")}
