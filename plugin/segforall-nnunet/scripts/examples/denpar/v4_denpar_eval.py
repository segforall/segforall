"""Avaliacao das tarefas extras do DenPAR (nivel osseo, instancias, pontos) sobre as previsoes do nnU-Net."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from v4_common.metrics import dice
from v4_common.metrics_tasks import coco_mask_ap, extract_points, match_points, split_instances, tolerance_f1
from v4_denpar_tasks import find_split

TOL_PX = 3.0  # tolerancia do F1 da linha ossea (mesma espessura da linha)
RAIO_PAREAMENTO = 10.0


def _png(p) -> np.ndarray:
    return np.array(Image.open(p))


def _n(caso: str) -> int:
    return int(caso.split("_")[1])


def _nivel_osseo(pred_dirs, gt_dir):
    rows, inter, soma = [], 0, 0
    for d in pred_dirs:
        for p in sorted(Path(d).glob("*.png")):
            pred, gt = _png(p), _png(Path(gt_dir) / p.name)
            f = tolerance_f1(pred == 1, gt == 1, TOL_PX)
            rows.append({"caso": p.stem, "dice": dice(pred, gt, 1), "precision": f["precision"],
                         "recall": f["recall"], "f1_tol3": f["f1"]})
            inter += int(((pred == 1) & (gt == 1)).sum())
            soma += int((pred == 1).sum() + (gt == 1).sum())
    df = pd.DataFrame(rows)
    res = {"n_imagens": len(df), "dice_medio": float(df.dice.mean()), "dice_global": 2 * inter / soma if soma else float("nan"),
           "f1_tol3_medio": float(df.f1_tol3.mean()), "precision_medio": float(df.precision.mean()),
           "recall_medio": float(df.recall.mean())}
    return df, res


def _instancias(pred_dirs, src):
    rows, gts, preds = [], [], []
    for d in pred_dirs:
        for p in sorted(Path(d).glob("*.png")):
            n = _n(p.stem)
            masks = sorted((Path(src) / find_split(src, n) / "Masks (Tooth-wise)" / str(n)).glob("mask*.png"))
            gt = np.stack([_png(m) > 0 for m in masks])
            inst = split_instances(_png(p))
            gts.append(gt)
            preds.append(inst)
            n_pred = int(len(np.unique(inst)) - (1 if (inst == 0).any() else 0))
            rows.append({"caso": p.stem, "n_gt": len(masks), "n_pred": n_pred, "erro_contagem": n_pred - len(masks)})
    df = pd.DataFrame(rows)
    ap = coco_mask_ap(gts, preds)
    res = {"n_imagens": len(df), **ap, "n_gt_total": int(df.n_gt.sum()), "n_pred_total": int(df.n_pred.sum()),
           "erro_contagem_medio_abs": float(df.erro_contagem.abs().mean())}
    return df, res


def _pontos(pred_dirs, src):
    rows = []
    for d in pred_dirs:
        for p in sorted(Path(d).glob("*.png")):
            n = _n(p.stem)
            kp = json.loads((Path(src) / find_split(src, n) / "Key Points Annotations" / f"{n}.json").read_text())
            pred = _png(p)
            for cls, nome, chave in ((1, "cej", "CEJ_Points"), (2, "apex", "Apex_Points")):
                m = match_points(extract_points(pred, cls), np.array(kp.get(chave) or [], dtype=float).reshape(-1, 2),
                                 RAIO_PAREAMENTO)
                rows.append({"caso": p.stem, "classe": nome, **m})
    df = pd.DataFrame(rows)
    res = {"n_imagens": int(df.caso.nunique())}
    for nome, g in df.groupby("classe"):
        tp, fp, fn = int(g.tp.sum()), int(g.fp.sum()), int(g.fn.sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        err = float((g.mean_error.fillna(0) * g.tp).sum() / tp) if tp else float("nan")
        res[nome] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if tp else 0.0, "erro_medio_px": err}
    return df, res


def avaliar_tarefa(tarefa: str, pred_dirs: list[Path], src: Path, gt_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Devolve (tabela por imagem, resumo em dict). `gt_dir` so e usado pelo nivel osseo; o resto le o DenPAR original em `src`."""
    if tarefa == "nivel_osseo":
        return _nivel_osseo(pred_dirs, gt_dir)
    if tarefa == "instancias":
        return _instancias(pred_dirs, src)
    if tarefa == "pontos":
        return _pontos(pred_dirs, src)
    raise ValueError(f"tarefa desconhecida: {tarefa}")


def resumo_tarefa(tarefa: str, df: pd.DataFrame, res: dict) -> str:
    if tarefa == "nivel_osseo":
        return (f"Dice medio por radiografia: {res['dice_medio']:.4f} | Dice global: {res['dice_global']:.4f}\n"
                f"F1 com tolerancia de 3 px: {res['f1_tol3_medio']:.4f} (precisao {res['precision_medio']:.3f}, "
                f"revocacao {res['recall_medio']:.3f}) em {res['n_imagens']} radiografias")
    if tarefa == "instancias":
        return (f"AP50 de mascara: {res['AP50']:.4f} | AP (0.50:0.95): {res['AP']:.4f} | dentes previstos "
                f"{res['n_pred_total']} contra {res['n_gt_total']} de referencia (erro medio absoluto de contagem "
                f"{res['erro_contagem_medio_abs']:.2f} por radiografia)")
    return "\n".join(f"{n}: precisao {res[n]['precision']:.3f}, revocacao {res[n]['recall']:.3f}, F1 {res[n]['f1']:.3f}, "
                     f"erro medio {res[n]['erro_medio_px']:.1f} px (tp {res[n]['tp']}, fp {res[n]['fp']}, fn {res[n]['fn']})"
                     for n in ("cej", "apex"))


def veredito_tarefa(tarefa: str, res: dict, crit: dict) -> tuple[bool | None, str]:
    """(ok, texto). Pontos-chave: sem limiar, so relato descritivo."""
    if tarefa == "nivel_osseo":
        ok = res["dice_medio"] >= crit["dice_min"]
        return ok, f"Dice medio {res['dice_medio']:.4f} (minimo {crit['dice_min']}): {'ok' if ok else 'NAO ATENDE'}"
    if tarefa == "instancias":
        ok = res["AP50"] >= crit["ap50_min"]
        return ok, f"AP50 de mascara {res['AP50']:.4f} (minimo {crit['ap50_min']}): {'ok' if ok else 'NAO ATENDE'}"
    return None, "pontos-chave: relato descritivo, sem limiar de aprovacao"
