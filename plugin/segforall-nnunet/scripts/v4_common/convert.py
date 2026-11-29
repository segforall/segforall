"""Converte imagens e mascaras num dataset do nnU-Net a partir de um mapeamento que o usuario preenche. Nao altera a origem.

Uso: python -m v4_common.convert scan <imagens> <mascaras> --out <trabalho>
     (preencher trabalho/mapping.json)
     python -m v4_common.convert run <trabalho> --out <dataset>
files.json liga cada caso aos arquivos originais e pode identificar pacientes: so o usuario o abre.
Codigo de saida: 0 concluido, 1 casos com problema ou recusados, 2 argumentos, pastas ou mapeamento invalidos.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from .convert_read import Recusa, entradas, nome_base, read_image, read_mask
from .privacy_check import _sem_stderr


def _saida_valida(out: Path, origens: list[Path]) -> bool:
    # samefile e nao comparacao de texto: o disco do macOS ignora maiusculas
    if any(p.exists() and any(o.exists() and p.samefile(o) for o in origens) for p in (out, *out.parents)):
        print("--out nao pode ficar dentro das pastas de origem")
        return False
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print("--out ja existe e nao esta vazia: use uma pasta nova")
        return False
    return True


def _indice(pasta: Path, sufixo: str) -> dict[str, list[Path]]:
    out = defaultdict(list)
    for p in entradas(pasta):
        out[nome_base(p).removesuffix(sufixo)].append(p)
    return out


def scan(images: Path, labels: Path, out: Path, image_suffix: str = "_0000", label_suffix: str = "") -> int:
    images, labels, out = Path(images).resolve(), Path(labels).resolve(), Path(out).resolve()
    if not (images.is_dir() and labels.is_dir()):
        print("pasta de imagens ou de mascaras invalida")
        return 2
    if not _saida_valida(out, [images, labels]):
        return 2
    imgs, labs = _indice(images, image_suffix), _indice(labels, label_suffix)
    if not imgs and not labs:
        print("nenhum caso encontrado")
        return 2
    casos, chaves, problemas = {}, set(), 0
    for n, stem in enumerate(sorted(set(imgs) | set(labs)), 1):
        cid = f"case_{n:03d}"
        i, m = imgs.get(stem, []), labs.get(stem, [])
        casos[cid] = {"image": str(i[0]) if len(i) == 1 else None, "mask": str(m[0]) if len(m) == 1 else None}
        motivos = []
        for lista, o_que, ler in ((i, "imagem", read_image), (m, "mascara", read_mask)):
            if len(lista) != 1:
                motivos.append(f"{o_que}: {'ausente' if not lista else 'mais de um arquivo'}")
                continue
            try:
                with _sem_stderr():
                    lido = ler(lista[0])
                chaves |= set(lido.get("parts", ()))
            except Recusa as e:
                motivos.append(f"{o_que}: {e}")
        if motivos:
            problemas += 1
            print(f"{cid}: {'; '.join(motivos)}")
    out.mkdir(parents=True, exist_ok=True)
    mapa = {"modality": "", "on_overlap": "refuse", "exclude": [],
            "labels": {k: {"name": "", "number": None} for k in sorted(chaves)}}
    (out / "mapping.json").write_text(json.dumps(mapa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "files.json").write_text(json.dumps({"images": str(images), "labels": str(labels), "cases": casos}, indent=2) + "\n",
                                    encoding="utf-8")
    print(f"{len(casos)} casos, {len(chaves)} rotulos de origem, {problemas} casos com problema.")
    print("Preencha mapping.json. files.json tem os caminhos originais: so o usuario o abre.")
    return 1 if problemas else 0


def place(mask: np.ndarray, mask_geometry: tuple, image_shape: tuple, image_geometry: tuple) -> np.ndarray:
    """Poe a mascara na grade da imagem sem interpolar: so deslocamento de voxels inteiros."""
    (ms, mo, md), (es, eo, ed) = mask_geometry, image_geometry
    if not (np.allclose(ms, es, atol=1e-4) and np.allclose(md, ed, atol=1e-4)):
        raise Recusa("espaçamento ou direção da máscara difere da imagem")
    desloc = np.linalg.inv(np.reshape(ed, (3, 3))) @ np.subtract(mo, eo) / es
    if not np.allclose(desloc, np.round(desloc), atol=1e-3):
        raise Recusa("grade da máscara deslocada em fração de voxel")
    idx = np.argwhere(mask) + np.round(desloc)[::-1].astype(int)
    if len(idx) and ((idx < 0).any() or (idx >= image_shape).any()):
        raise Recusa("voxels rotulados fora da imagem")
    out = np.zeros(image_shape, bool)
    out[tuple(idx.T)] = True
    return out


def _validar(mapa: dict, casos: dict) -> str | None:
    """Motivo pelo qual o mapeamento nao pode ser usado, ou None."""
    if not (isinstance(mapa.get("modality"), str) and mapa["modality"].strip()):
        return "preencha modality (ex.: CT, MR, XR)"
    if mapa["modality"].strip().upper() in ("CT", "TC") and mapa["modality"].strip() != "CT":
        return "para tomografia escreva modality exatamente como CT (o nnU-Net so aplica a normalizacao de TC assim)"
    if mapa.get("on_overlap") not in ("refuse", "higher_wins"):
        return "on_overlap deve ser refuse ou higher_wins"
    if not isinstance(mapa.get("exclude"), list) or any(c not in casos for c in mapa["exclude"]):
        return "exclude deve listar casos existentes"
    nomes: dict[int, str] = {}
    for item in mapa["labels"].values():
        nome, numero = item.get("name"), item.get("number")
        if not (isinstance(nome, str) and nome.strip()) or type(numero) is not int or not 0 <= numero <= 255:
            return "todo rotulo precisa de name e de number inteiro de 0 a 255"
        if numero and (nomes.setdefault(numero, nome.strip()) != nome.strip() or nome.strip() == "background"):
            return "um nome por numero; 'background' e so o numero 0"
    if len(set(nomes.values())) != len(nomes):
        return "o mesmo nome em dois numeros"
    if sorted(nomes) != list(range(1, len(nomes) + 1)):
        return "os numeros precisam ser consecutivos a partir de 0"
    return None


def _caso(arquivos: dict, mapa: dict) -> tuple[dict, np.ndarray]:
    """(imagem lida, mascara final uint8); levanta Recusa."""
    if not (arquivos.get("image") and arquivos.get("mask")):
        raise Recusa("imagem ou máscara ausente, ou mais de um arquivo")
    imagem, mascara = read_image(arquivos["image"]), read_mask(arquivos["mask"])
    if set(mascara["parts"]) - set(mapa["labels"]):
        raise Recusa("rótulo que não está no mapeamento; rode o scan de novo")
    g, gm = imagem["geometry"], mascara["geometry"]
    if (g is None) != (gm is None):
        raise Recusa("imagem e máscara de dimensões diferentes")
    forma = imagem["array"].shape if g else imagem["array"].shape[:2]
    if g:
        place(np.zeros(next(iter(mascara["parts"].values())).shape, bool), gm, forma, g)  # confere a grade mesmo sem rotulo
    elif next(iter(mascara["parts"].values())).shape != forma:
        raise Recusa("tamanho da máscara diferente da imagem")
    final = np.zeros(forma, np.uint8)
    por_numero = sorted((mapa["labels"][k]["number"], k) for k in mascara["parts"])
    for numero, chave in por_numero:
        if not numero:
            continue
        voxels = mascara["parts"][chave]
        if g:
            voxels = place(voxels, gm, forma, g)
        if mapa["on_overlap"] == "refuse" and ((final != 0) & (final != numero) & voxels).any():
            raise Recusa("estruturas sobrepostas (defina on_overlap se o número maior deve prevalecer)")
        final[voxels] = numero
    return imagem, final


def _gravar(out: Path, cid: str, imagem: dict, final: np.ndarray) -> str:
    """Grava imagem e rotulo como arquivos novos, so com a geometria; devolve a extensao."""
    a, g = imagem["array"], imagem["geometry"]
    ext = ".nii.gz" if g else ".png"
    canais = [a] if g or a.ndim == 2 else [a[..., i] for i in range(a.shape[2])]
    destinos = [(out / "imagesTr" / f"{cid}_{i:04d}{ext}", c) for i, c in enumerate(canais)]
    destinos.append((out / "labelsTr" / f"{cid}{ext}", final))
    for destino, dados in destinos:
        destino.parent.mkdir(parents=True, exist_ok=True)
        if g:
            im = sitk.GetImageFromArray(dados)
            im.SetSpacing(g[0])
            im.SetOrigin(g[1])
            im.SetDirection(g[2])
            sitk.WriteImage(im, str(destino))
        else:
            Image.fromarray(dados).save(destino)
    return ext


def run(work: Path, out: Path) -> int:
    work, out = Path(work).resolve(), Path(out).resolve()
    try:
        mapa = json.loads((work / "mapping.json").read_text(encoding="utf-8-sig"))
        arquivos = json.loads((work / "files.json").read_text(encoding="utf-8"))
        casos = arquivos["cases"]
        erro = _validar(mapa, casos)
        origens = [Path(arquivos["images"]), Path(arquivos["labels"])]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        erro = "mapping.json ou files.json ausente ou ilegivel"
    if erro:
        print(erro)
        return 2
    if not _saida_valida(out, origens):
        return 2
    formato, ext, feitos, recusados = None, "", 0, 0
    for cid, caso in casos.items():
        if cid in mapa["exclude"]:
            continue
        try:
            with _sem_stderr():
                imagem, final = _caso(caso, mapa)
                este = (imagem["geometry"] is None, imagem["array"].ndim)
                if formato not in (None, este):
                    raise Recusa("dimensão ou número de canais diferente dos outros casos")
                ext = _gravar(out, cid, imagem, final)
            formato, feitos = este, feitos + 1
        except Recusa as e:
            recusados += 1
            print(f"{cid}: {e}")
        except Exception:  # a mensagem pode conter caminho
            recusados += 1
            print(f"{cid}: falha ao converter ou gravar")
    print(f"{feitos} casos convertidos, {recusados} recusados, {len(mapa['exclude'])} excluidos.")
    if recusados or not feitos:
        print("dataset.json NAO foi gravado: corrija ou liste os casos em exclude e converta para uma pasta nova.")
        return 1
    colorida = formato == (True, 3)
    nomes = {item["name"].strip(): item["number"] for item in mapa["labels"].values() if item["number"]}
    dataset = {"channel_names": {"0": "R", "1": "G", "2": "B"} if colorida else {"0": mapa["modality"].strip()},
               "labels": {"background": 0, **dict(sorted(nomes.items(), key=lambda t: t[1]))},
               "numTraining": feitos, "file_ending": ext}
    (out / "dataset.json").write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # a mensagem padrao repete os argumentos, que podem identificar pacientes
        self.exit(2, "argumentos invalidos; veja python -m v4_common.convert --help\n")


def main(argv=None) -> int:
    ap = _Parser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("images")
    s.add_argument("labels")
    s.add_argument("--out", required=True)
    s.add_argument("--image-suffix", default="_0000")
    s.add_argument("--label-suffix", default="")
    r = sub.add_parser("run")
    r.add_argument("work")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            return run(a.work, a.out)
        return scan(a.images, a.labels, a.out, a.image_suffix, a.label_suffix)
    except OSError:
        print("nao foi possivel ler as pastas ou gravar a saida")
        return 2


if __name__ == "__main__":
    sys.exit(main())
