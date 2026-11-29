"""Usa um modelo nnU-Net exportado em casos novos: le o zip, confere e prepara os casos e resume as saidas.

Nao altera os originais e nao pula nenhum arquivo em silencio. So para pesquisa, nunca para decisao clinica.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import SimpleITK as sitk
from PIL import Image

from .freeze import _n_canais

CHECKPOINTS = ("checkpoint_final.pth", "checkpoint_best.pth")


def inspect_model(zip_path: Path) -> dict:
    """Tudo o que a previsao precisa, lido do proprio zip. Confira a origem: um modelo pode executar codigo ao ser carregado."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            nomes = z.namelist()
            if any(n.startswith(("/", "\\")) or ":" in n or ".." in PurePosixPath(n.replace("\\", "/")).parts for n in nomes):
                raise ValueError("zip com caminhos que saem da pasta de destino")
            achados = [m for n in nomes if (m := re.fullmatch(r"((Dataset(\d{3})_[^/]+)/([^/]+?)__([^/]+?)__([^/]+))/dataset\.json", n))]
            if len(achados) != 1:
                raise ValueError(f"o zip precisa ter exatamente um modelo; achei {len(achados)}")
            base, dataset, numero, trainer, plans, config = achados[0].groups()
            dj = json.loads(z.read(achados[0].group(0)))
    except (zipfile.BadZipFile, OSError, json.JSONDecodeError) as e:
        raise ValueError(f"nao e um zip de modelo legivel ({type(e).__name__})") from None
    existe = set(nomes)
    cv = [m for n in nomes if (m := re.fullmatch(re.escape(base) + r"/(crossval_results_folds_([\d_]+))/postprocessing\.pkl", n))]
    if len(cv) != 1:
        raise ValueError("falta o pos-processamento da validacao cruzada no zip (rode find_best_configuration antes de exportar)")
    if f"{base}/plans.json" not in existe:
        raise ValueError("falta o plans.json do modelo no zip")
    folds = [int(v) for v in cv[0].group(2).split("_")]
    usados = set()
    for k in folds:
        achou = [c for c in CHECKPOINTS if f"{base}/fold_{k}/{c}" in existe]
        if len(achou) != 1:
            raise ValueError(f"fold {k}: esperado um checkpoint, achei {len(achou)}")
        usados.add(achou[0])
    if len(usados) != 1:
        raise ValueError("os folds usam checkpoints diferentes")
    rotulos = dj["labels"]
    if not all(isinstance(v, int) for v in rotulos.values()):
        raise ValueError("rotulos por regiao nao sao atendidos")
    n = _n_canais(dj)
    return {"dataset": dataset, "dataset_id": int(numero), "trainer": trainer, "plans": plans, "config": config, "folds": folds,
            "checkpoint": usados.pop(), "labels": rotulos, "n_files": n, "rgb": n == 1 and len(dj["channel_names"]) == 3,
            "ending": dj["file_ending"], "model_dir": base}


def _conferir(path: Path, model: dict) -> tuple:
    """Geometria do arquivo; levanta ValueError com o motivo."""
    try:
        if model["ending"] in (".png", ".bmp", ".tif"):
            with Image.open(path) as im:
                im.load()
                if getattr(im, "n_frames", 1) > 1:
                    raise ValueError("imagem com varios quadros")
                cores = ("RGB",) if model["rgb"] else ("L", "I", "I;16", "I;16B", "1")
                if im.mode not in cores:
                    raise ValueError(f"o modelo espera imagem {'colorida (RGB)' if model['rgb'] else 'em tons de cinza'}")
                return (im.size,)
        im = sitk.ReadImage(str(path))
    except ValueError:
        raise
    except Exception:
        raise ValueError("arquivo ilegivel") from None
    if im.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("o modelo espera um canal por arquivo")
    if model["config"] == "2d":
        if im.GetDimension() not in (2, 3):
            raise ValueError("o modelo 2d espera uma imagem ou um volume")
    elif im.GetDimension() != 3 or im.GetSize()[2] < 2:
        raise ValueError("o modelo 3D espera um volume com mais de um corte")
    return im.GetSize(), tuple(np.round(im.GetSpacing(), 4)), tuple(np.round(im.GetOrigin(), 3)), tuple(np.round(im.GetDirection(), 4))


def prepare_cases(source: Path, model: dict, dest: Path) -> tuple[list[str], dict[str, str]]:
    """(ids aceitos, {id ou nome recusado: motivo}); copia os aceitos para dest com os nomes do nnU-Net."""
    source, dest, ext, n = Path(source), Path(dest), model["ending"], model["n_files"]
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("a pasta de trabalho precisa estar vazia")
    casos, recusados = defaultdict(list), {}
    for p in sorted(source.iterdir()):
        if p.name == ".DS_Store" or p.name.startswith("._"):  # lixo conhecido do macOS
            continue
        if p.name.startswith("."):
            recusados[p.name] = "arquivo oculto"
            continue
        if p.is_dir() or not p.name.endswith(ext):
            recusados[p.name] = f"nao e um arquivo {ext}"
            continue
        stem = p.name[: -len(ext)]
        # com um canal so o sufixo _0000 e do nnU-Net; qualquer outro numero faz parte do nome do caso
        m = re.fullmatch(r"(.+)_(0000)" if n == 1 else r"(.+)_(\d{4})", stem)
        casos[m.group(1) if m else stem].append((int(m.group(2)) if m else None, p))
    dest.mkdir(parents=True, exist_ok=True)
    aceitos = []
    for cid, arquivos in sorted(casos.items()):
        canais = [c for c, _ in arquivos]
        if n == 1 and canais in ([None], [0]):
            canais = [0]
        if sorted(canais, key=str) != list(range(n)):
            recusados[cid] = f"esperado(s) {n} arquivo(s) de canal; achei {len(arquivos)} (ausente ou repetido)"
            continue
        try:
            geometrias = [_conferir(p, model) for _, p in arquivos]
            if any(g != geometrias[0] for g in geometrias):
                raise ValueError("os canais tem geometrias diferentes")
        except ValueError as e:
            recusados[cid] = str(e)
            continue
        for canal, (_, p) in zip(canais, arquivos):
            shutil.copy(p, dest / f"{cid}_{canal:04d}{ext}")
        aceitos.append(cid)
    return aceitos, recusados


def _texto(v: str) -> str:
    return "'" + v if v[:1] in ("=", "+", "-", "@") else v  # a planilha nao executa como formula


def summarize_outputs(pred: Path, ids: list[str], model: dict, out: Path) -> list[str]:
    """Grava volumes.csv e review.csv; devolve os casos que pedem revisao."""
    pred, out, ext = Path(pred), Path(out), model["ending"]
    if not ids:
        raise ValueError("nenhum caso para resumir")
    faltam = [c for c in ids if not (pred / f"{c}{ext}").is_file()]
    if faltam:
        raise ValueError(f"o modelo nao gerou saida para {len(faltam)} caso(s): {faltam[:5]}")
    rotulos = {nome: v for nome, v in model["labels"].items() if v}
    volumes, revisar = [], {}
    for cid in ids:
        if ext in (".png", ".bmp", ".tif"):
            a, escala, unidade = np.array(Image.open(pred / f"{cid}{ext}")), 1.0, "pixels"
        else:
            im = sitk.ReadImage(str(pred / f"{cid}{ext}"))
            a = sitk.GetArrayFromImage(im)
            escala, unidade = (1.0, "pixels") if im.GetDimension() == 2 else (float(np.prod(im.GetSpacing())) / 1000.0, "mL")
        medidas = {nome: round(float((a == v).sum()) * escala, 3) for nome, v in rotulos.items()}
        volumes.append({"caso": _texto(cid), "unidade": unidade, **medidas})
        ausentes = [nome for nome, v in rotulos.items() if not (a == v).any()]
        if not (a != 0).any():
            revisar[cid] = "previsão vazia"
        elif ausentes:
            revisar[cid] = f"rótulos ausentes: {', '.join(ausentes)}"
    out.mkdir(parents=True, exist_ok=True)
    for nome, campos, linhas in (("volumes.csv", list(volumes[0]), volumes),
                                 ("review.csv", ["caso", "motivo"], [{"caso": _texto(c), "motivo": m} for c, m in revisar.items()])):
        with open(out / nome, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            w.writerows(linhas)
    return list(revisar)
