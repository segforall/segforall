"""Le as fontes do convert: imagem (arquivo ou serie DICOM) e mascara, como arrays, geometria e rotulos nomeados.

Tudo o que nao pode ser lido com seguranca vira Recusa, com um motivo fixo que nunca traz nome de arquivo.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from .inspect_dataset import EXTS_2D, MAX_LABELS, _split_name

EXTS_3D = (".nii.gz", ".nii", ".nrrd", ".mha")
SEM_SUPORTE = "formato não suportado (DICOM SEG, RTSTRUCT, polígonos e outros ficam de fora)"


class Recusa(Exception):
    pass


def entradas(pasta: Path) -> list[Path]:
    return sorted(p for p in Path(pasta).iterdir() if not p.name.startswith("."))


def nome_base(p: Path) -> str:
    if p.is_dir():
        return p.name
    stem, ext = _split_name(p.name)
    return stem.removesuffix(".seg") if ext else p.stem


def _geometria(im) -> tuple:
    return im.GetSpacing(), im.GetOrigin(), im.GetDirection()


def _ler_2d(path: Path, mascara: bool) -> np.ndarray:
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) > 1:
            raise Recusa("imagem 2D com vários quadros")
        if im.getexif().get(0x0112, 1) != 1:  # o visualizador gira, a leitura nao: a mascara sairia desalinhada
            raise Recusa("imagem com rotação EXIF; salve sem rotação")
        if mascara and im.mode == "P" and "transparency" in im.info:
            raise Recusa("máscara com transparência")
        if im.mode in ("RGBA", "LA", "PA"):
            if np.array(im.getchannel("A")).min() < 255:
                raise Recusa("arquivo com transparência")
            im = im.convert("RGB" if im.mode != "LA" else "L")
        if im.mode == "P":  # o indice da paleta muda entre arquivos; o que o usuario ve e a cor
            im = im.convert("RGB")
        if im.mode not in ("1", "L", "P", "RGB", "I", "I;16", "I;16B"):
            raise Recusa("tipo de pixel 2D não suportado")
        a = np.array(im)
    if a.dtype == bool:
        return a.astype(np.uint8)
    if a.dtype != np.uint8:
        if a.min() < 0 or a.max() > 65535:
            raise Recusa("valores 2D fora de 16 bits")
        a = a.astype(np.uint16)
    return a


def _serie_dicom(pasta: Path) -> dict:
    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(pasta))
    if len(ids) != 1:
        raise Recusa("a pasta precisa ter exatamente uma série DICOM")
    nomes = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(pasta), ids[0])
    if {Path(n).name for n in nomes} != {p.name for p in entradas(pasta)}:
        raise Recusa("há arquivos fora da série DICOM na pasta")
    if len(nomes) < 2:
        raise Recusa("série DICOM com menos de 2 cortes")
    posicoes, grades, escalas = [], [], set()
    for n in nomes:
        r = sitk.ImageFileReader()
        r.SetFileName(n)
        r.ReadImageInformation()
        if r.HasMetaDataKey("0008|0060") and r.GetMetaData("0008|0060").strip() in ("RTSTRUCT", "SEG"):
            raise Recusa(SEM_SUPORTE)
        posicoes.append([float(v) for v in r.GetMetaData("0020|0032").split("\\")])
        orientacao = [float(v) for v in r.GetMetaData("0020|0037").split("\\")]
        grades.append(orientacao + list(r.GetSize()) + list(r.GetSpacing()[:2]))
        escalas.add(tuple(float(r.GetMetaData(k)) if r.HasMetaDataKey(k) else None for k in ("0028|1052", "0028|1053")))
    if not np.allclose(grades, grades[0], atol=1e-4):
        raise Recusa("cortes com orientação, tamanho ou tamanho de pixel diferentes")
    normal = np.cross(orientacao[:3], orientacao[3:])
    passos = np.diff(np.array(posicoes), axis=0)
    ao_longo = passos @ normal
    medio = abs(ao_longo.mean())
    if medio == 0 or np.ptp(ao_longo) > 0.01 * medio:
        raise Recusa("espaçamento irregular entre os cortes")
    if np.linalg.norm(passos - np.outer(ao_longo, normal), axis=1).max() > 0.01 * medio:
        raise Recusa("cortes deslocados em relação à normal (gantry inclinado)")
    leitor = sitk.ImageSeriesReader()
    leitor.SetFileNames(nomes)
    if len(escalas) > 1:  # o leitor usaria o tipo do primeiro corte e truncaria os outros sem avisar
        leitor.SetOutputPixelType(sitk.sitkFloat32)
    im = leitor.Execute()
    if im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1:
        raise Recusa("série DICOM que não é um volume de um canal")
    return {"array": sitk.GetArrayFromImage(im), "geometry": _geometria(im)}


def _imagem(path: Path) -> dict:
    if path.is_dir():
        return _serie_dicom(path)
    nome = path.name.lower()
    if nome.endswith(EXTS_2D):
        return {"array": _ler_2d(path, mascara=False), "geometry": None}
    if not nome.endswith(EXTS_3D):
        raise Recusa(SEM_SUPORTE)
    im = sitk.ReadImage(str(path))
    if im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1:
        raise Recusa("arquivo 3D que não é um volume de um canal")
    return {"array": sitk.GetArrayFromImage(im), "geometry": _geometria(im)}


def _partes_por_valor(a: np.ndarray) -> dict:
    valores = np.unique(a)
    if len(valores) > MAX_LABELS:
        raise Recusa("valores demais para uma máscara (parece uma imagem)")
    if not np.array_equal(valores, np.round(valores)):
        raise Recusa("máscara com valores não inteiros")
    return {f"value:{int(v)}": a == v for v in valores}


def _partes_por_cor(a: np.ndarray) -> dict:
    cores = np.unique(a.reshape(-1, 3), axis=0)
    if len(cores) > MAX_LABELS:
        raise Recusa("cores demais para uma máscara (parece uma imagem)")
    return {"color:" + ",".join(str(int(v)) for v in c): (a == c).all(axis=2) for c in cores}


def _segmentos(im) -> dict:
    meta = {k: im.GetMetaData(k) for k in im.GetMetaDataKeys()}
    indices = sorted(int(m.group(1)) for k in meta if (m := re.fullmatch(r"Segment(\d+)_Name", k)))
    if not indices:
        raise Recusa(".seg.nrrd sem a descrição dos segmentos")
    a = sitk.GetArrayFromImage(im)
    if a.ndim == 3:
        a = a[..., None]
    partes, descritos = {}, [set() for _ in range(a.shape[3])]
    for i in indices:
        nome = meta[f"Segment{i}_Name"]
        valor, camada = int(meta[f"Segment{i}_LabelValue"]), int(meta.get(f"Segment{i}_Layer", 0))
        if f"segment:{nome}" in partes:
            raise Recusa("dois segmentos com o mesmo nome")
        descritos[camada].add(valor)
        partes[f"segment:{nome}"] = a[..., camada] == valor
    for camada, valores in enumerate(descritos):
        if set(np.unique(a[..., camada]).tolist()) - valores - {0}:
            raise Recusa("valor na máscara sem segmento que o descreva")
    return partes


def _mascara_arquivo(path: Path) -> dict:
    nome = path.name.lower()
    if nome.endswith(EXTS_2D):
        a = _ler_2d(path, mascara=True)
        return {"parts": _partes_por_cor(a) if a.ndim == 3 else _partes_por_valor(a), "geometry": None}
    if not nome.endswith(EXTS_3D):
        raise Recusa(SEM_SUPORTE)
    im = sitk.ReadImage(str(path))
    if im.GetDimension() != 3:
        raise Recusa("máscara 3D que não é um volume")
    if nome.endswith(".seg.nrrd") or im.HasMetaDataKey("Segment0_Name"):
        return {"parts": _segmentos(im), "geometry": _geometria(im)}
    if im.GetNumberOfComponentsPerPixel() != 1:
        raise Recusa("máscara 3D com mais de um canal")
    return {"parts": _partes_por_valor(sitk.GetArrayFromImage(im)), "geometry": _geometria(im)}


def _mascara_pasta(pasta: Path) -> dict:
    partes, geometria, formato = {}, None, None
    for p in entradas(pasta):
        if p.is_dir():
            raise Recusa("subpasta dentro da pasta de estruturas")
        m = _mascara_arquivo(p)
        nao_zero = [v for k, v in m["parts"].items() if k.startswith("value:") and k != "value:0"]
        if len(nao_zero) > 1 or not all(k.startswith("value:") for k in m["parts"]):
            raise Recusa("arquivo de estrutura que não é uma máscara binária")
        voxels = nao_zero[0] if nao_zero else np.zeros(next(iter(m["parts"].values())).shape, bool)
        g = m["geometry"]
        if partes and (voxels.shape != formato or (g is None) != (geometria is None)
                       or g is not None and not all(np.allclose(x, y, atol=1e-4) for x, y in zip(g, geometria))):
            raise Recusa("arquivos de estrutura com geometrias diferentes")
        chave = f"structure:{nome_base(p)}"
        if chave in partes:
            raise Recusa("dois arquivos para a mesma estrutura")
        partes[chave], geometria, formato = voxels, g, voxels.shape
    if not partes:
        raise Recusa("pasta de estruturas vazia")
    return {"parts": partes, "geometry": geometria}


def _seguro(funcao, path: Path) -> dict:
    try:
        return funcao(Path(path))
    except Recusa:
        raise
    except Exception:  # a mensagem original pode conter o caminho do arquivo
        raise Recusa("arquivo ilegível") from None


def read_image(path: Path) -> dict:
    """{"array": z,y,x ou y,x[,3], "geometry": (espacamento, origem, direcao) ou None em 2D}."""
    return _seguro(_imagem, path)


def read_mask(path: Path) -> dict:
    """{"parts": {chave de origem: voxels bool}, "geometry": como em read_image}."""
    return _seguro(lambda p: _mascara_pasta(p) if p.is_dir() else _mascara_arquivo(p), path)
