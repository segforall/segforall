"""Dice, HD95, intervalo bootstrap e lateralidade sobre arrays numpy (3D ou 2D)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage


def dice(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    p, g = pred == label, gt == label
    if not p.any() and not g.any():
        return float("nan")  # estrutura ausente nos dois: nao ha o que medir
    return float(2 * (p & g).sum() / (p.sum() + g.sum()))


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def hd95(pred: np.ndarray, gt: np.ndarray, label: int, spacing: tuple[float, ...]) -> float:
    p, g = pred == label, gt == label
    if not p.any() or not g.any():
        return float("nan")
    sp, sg = _surface(p), _surface(g)
    d_to_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    d_to_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return float(np.percentile(np.concatenate([d_to_g[sp], d_to_p[sg]]), 95))


def bootstrap_ci(values: Sequence[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def confusion(pred: np.ndarray, gt: np.ndarray, n_labels: int) -> np.ndarray:
    """Linha = referencia, coluna = predicao."""
    idx = gt.astype(np.int64).ravel() * n_labels + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=n_labels * n_labels).reshape(n_labels, n_labels)


def side_swap_fraction(conf: np.ndarray, pairs=((1, 2), (3, 4))) -> float:
    """Voxels de cada estrutura do par previstos como o outro lado, sobre todos os voxels de referencia dos pares."""
    swapped = sum(conf[a, b] + conf[b, a] for a, b in pairs)
    total = sum(conf[a].sum() + conf[b].sum() for a, b in pairs)
    return float(swapped / total) if total else float("nan")
