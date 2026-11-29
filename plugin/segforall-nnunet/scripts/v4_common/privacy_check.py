"""Aponta onde pacientes podem ser identificaveis numa pasta de dataset. So relata: nao altera nenhum arquivo.

Uso: python -m v4_common.privacy_check <pasta> --out <relatorio.json fora da pasta>
O terminal nunca mostra valores nem nomes de arquivo (um agente de IA le a saida); os caminhos vao so para o relatorio.
Codigo de saida: 0 nada encontrado, 1 algo encontrado ou nao verificado, 2 pasta invalida ou vazia, ou --out dentro dela.
Nao achar nada NAO significa que os dados estao anonimizados.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

LIMITES = ("Not detected: text burned into pixels, faces reconstructable from head CT, person names in file names "
           "without a pattern, tags inside DICOM sequences, contents of spreadsheets, documents and archives.")

# shortcut: so campos de primeiro nivel; tags dentro de sequencias nao sao lidas
DICOM_TAGS = (
    "0008|0012", "0008|0020", "0008|0021", "0008|0022", "0008|0023", "0008|0050", "0008|0080", "0008|0081", "0008|0090",
    "0008|0092", "0008|0094", "0008|1010", "0008|1048", "0008|1050", "0008|1060", "0008|1070", "0010|0010", "0010|0020",
    "0010|0030", "0010|0032", "0010|1000", "0010|1001", "0010|1005", "0010|1040", "0010|1060", "0010|2154", "0010|21b0",
    "0010|4000", "0020|0010", "0032|1032", "0040|0006", "0040|a123")
NIFTI_CAMPOS = {"db_name": (14, 32), "descrip": (148, 228), "aux_file": (228, 252), "intent_name": (328, 344)}
NRRD_TECNICAS = {"itk_inputfiltername", "modality"}
# chaves que o ITK copia de um NIfTI ao converter; descrip, aux_file e intent_name sao texto livre e ficam de fora
DO_NIFTI = re.compile(r"itk_original_(direction|spacing)|itk_sform_corrected|(pix)?dim\[\d\]|[qs]form_code(_name)?|qto_xyz|srow_[xyz]"
                      r"|quatern_[bcd]|qoffset_[xyz]|scl_(slope|inter)|cal_(min|max)|intent_(code|p\d)|slice_(code|duration|start|end)"
                      r"|toffset|vox_offset|xyzt_units|dim_info|bitpix|datatype|nifti_type|qfac", re.I)
NRRD_COMENTARIOS = ("# Complete NRRD file format specification at:", "# http://teem.sourceforge.net/nrrd/format.html")
MHA_TECNICAS = {k.lower() for k in (
    "ObjectType", "ObjectSubType", "NDims", "BinaryData", "BinaryDataByteOrderMSB", "ElementByteOrderMSB", "CompressedData",
    "CompressedDataSize", "TransformMatrix", "Offset", "Position", "Origin", "Orientation", "Rotation", "CenterOfRotation",
    "AnatomicalOrientation", "ElementSpacing", "ElementSize", "DimSize", "ElementType", "ElementNumberOfChannels",
    "ElementMin", "ElementMax", "HeaderSize", "ElementDataFile", "ITK_InputFilterName", "modality")}
IMAGEM_TECNICAS = {"dpi", "aspect", "gamma", "transparency", "compression", "progressive", "progression", "srgb",
                   "chromaticity", "icc_profile", "interlace", "resolution"}
TIFF_TAGS = {269: "DocumentName", 270: "ImageDescription", 306: "DateTime", 315: "Artist", 316: "HostComputer",
             700: "XMP", 33432: "Copyright", 34665: "exif"}
PADROES = {
    "date": re.compile(r"(?<!\d)(?:(?:19|20)\d\d[-_.]?(?:0[1-9]|1[0-2])[-_.]?(?:0[1-9]|[12]\d|3[01])"
                       r"|(?:0[1-9]|[12]\d|3[01])[-_.]?(?:0[1-9]|1[0-2])[-_.]?(?:19|20)\d\d)(?!\d)"),
    "long number": re.compile(r"\d{6,}"),
    "e-mail": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
}
# so estes nomes de campo podem ir ao terminal: qualquer outra chave pode ser ela mesma um dado do paciente
CONHECIDOS = set(DICOM_TAGS) | set(NIFTI_CAMPOS) | set(TIFF_TAGS.values()) | set(PADROES) | {
    "private tag", "extension", "content", "comment", "exif", "ITK_FileNotes"}


def _dicom(path: Path) -> list[str]:
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    r = sitk.ImageFileReader()
    r.SetImageIO("GDCMImageIO")
    r.SetFileName(str(path))
    r.LoadPrivateTagsOn()  # sem isto o ITK pula as tags privadas
    r.ReadImageInformation()
    out = []
    for k in r.GetMetaDataKeys():
        if int(k.split("|")[0], 16) % 2:
            out.append("private tag")
        elif k in DICOM_TAGS and r.GetMetaData(k).strip():
            out.append(k)
    return out


def _nifti(path: Path) -> list[str]:
    """So NIfTI-1 de arquivo unico ou .nii.gz; qualquer outra coisa vira nao verificado."""
    abrir = gzip.open if path.name.lower().endswith(".gz") else open
    with abrir(path, "rb") as f:
        h = f.read(352)
    if len(h) < 349 or 348 not in (int.from_bytes(h[:4], "little"), int.from_bytes(h[:4], "big")):
        raise ValueError("nao e NIfTI-1")
    out = [nome for nome, (a, b) in NIFTI_CAMPOS.items() if h[a:b].strip(b"\0 ")]
    return out + (["extension"] if h[348] else [])


def _linhas_cabecalho(path: Path, fim) -> list[str]:
    """Linhas de texto ate `fim(linha)`; levanta erro se um cabecalho passar de 1 MB."""
    linhas, lidos = [], 0
    with open(path, "rb") as f:
        while lidos < 1 << 20:
            bruta = f.readline(1 << 20)
            lidos += len(bruta)
            linha = bruta.decode("utf-8", "replace").rstrip("\r\n")
            if not bruta:
                return linhas
            linhas.append(linha)
            if fim(linha):
                return linhas
    raise ValueError("cabecalho grande demais")


def _nrrd(path: Path) -> list[str]:
    linhas = _linhas_cabecalho(path, lambda l: not l)
    if not linhas or not linhas[0].startswith("NRRD") or (path.suffix.lower() == ".nrrd" and linhas[-1]):
        raise ValueError("cabecalho NRRD incompleto")
    out = []
    for l in linhas[1:]:
        if l.startswith("#"):
            if l not in NRRD_COMENTARIOS:
                out.append("comment")
        elif ":=" in l:
            chave, valor = l.split(":=", 1)
            if valor.strip() and chave.lower() not in NRRD_TECNICAS and not DO_NIFTI.fullmatch(chave):
                out.append(chave)
        elif l.lower().startswith("content:"):
            out.append("content")
    return out


def _mha(path: Path) -> tuple[list[str], str]:
    """(campos suspeitos, nome do arquivo de dados citado)."""
    linhas = _linhas_cabecalho(path, lambda l: l.startswith("ElementDataFile"))
    if not linhas or not linhas[-1].startswith("ElementDataFile"):
        raise ValueError("cabecalho MetaImage incompleto")
    pares = [(k.strip(), v.strip()) for k, _, v in (l.partition("=") for l in linhas)]
    suspeitas = [k for k, v in pares if v and k.lower() not in MHA_TECNICAS and not DO_NIFTI.fullmatch(k)]
    return suspeitas, pares[-1][1]


def _imagem(path: Path) -> list[str]:
    from PIL import Image, ImageSequence

    out = []
    with Image.open(path) as im:
        tiff = im.format == "TIFF"
        for quadro in ImageSequence.Iterator(im):
            quadro.load()  # blocos de texto do PNG podem vir depois dos pixels
            for k in quadro.info:
                k = str(k)
                if k not in IMAGEM_TECNICAS and not k.startswith(("jfif", "adobe")):
                    out.append(k)
            if tiff:
                out += [nome for tag, nome in TIFF_TAGS.items() if tag in quadro.tag_v2]
            elif len(quadro.getexif()):
                out.append("exif")
    return out


@contextlib.contextmanager
def _sem_stderr():
    """GDCM e libtiff escrevem avisos com o caminho direto no descritor 2, por baixo do Python."""
    sys.stderr.flush()
    salvo, nulo = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(nulo, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(salvo, 2)
        os.close(salvo)
        os.close(nulo)


def _campos(path: Path) -> tuple[list[str] | None, str]:
    """(campos suspeitos ou None se o formato nao e verificado, arquivo de dados citado)."""
    if path.is_symlink() or not path.is_file():
        return None, ""
    nome = path.name.lower()
    with open(path, "rb") as f:
        dicom = f.read(132)[128:] == b"DICM"
    if dicom or nome.endswith(".dcm"):
        return _dicom(path), ""
    if nome.endswith((".nii", ".nii.gz")):
        return _nifti(path), ""
    if nome.endswith((".nrrd", ".nhdr")):
        return _nrrd(path), ""
    if nome.endswith((".mha", ".mhd")):
        return _mha(path)
    if nome.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        return _imagem(path), ""
    return None, ""


def check_folder(folder: Path) -> tuple[int, list[dict]]:
    """(arquivos vistos, achados). Achado: {"path": relativo, "kind": header|name|not_checked, "fields": [...]}."""
    folder = Path(folder).resolve()
    achados, total, dados = [], 0, set()

    def add(p: Path, kind: str, fields=()):
        achados.append({"path": p.relative_to(folder).as_posix(), "kind": kind, "fields": sorted(set(fields))})

    def nome(p: Path):
        achou = [k for k, rx in PADROES.items() if rx.search(p.name)]
        if achou:
            add(p, "name", achou)

    def erro_de_pasta(e: OSError):
        add(Path(e.filename), "not_checked")

    nome(folder)
    for raiz, pastas, arquivos in os.walk(folder, onerror=erro_de_pasta):
        for d in pastas:
            p = Path(raiz) / d
            nome(p)
            if p.is_symlink():
                total += 1
                add(p, "not_checked")
        for a in sorted(arquivos):
            if a == ".DS_Store":
                continue
            p = Path(raiz) / a
            total += 1
            nome(p)
            try:
                with _sem_stderr():
                    campos, citado = _campos(p)
            except Exception:  # a mensagem do erro pode conter caminho ou valor
                campos, citado = None, ""
            if citado.lower().endswith((".raw", ".zraw")):
                dados.add(Path(os.path.normpath(p.parent / citado)))
            if campos is None:
                add(p, "not_checked")
            elif campos:
                add(p, "header", campos)
    achados = [x for x in achados if not (x["kind"] == "not_checked" and folder / x["path"] in dados)]
    return total, achados


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # a mensagem padrao repete os argumentos, que podem ser nomes de paciente
        self.exit(2, "Invalid arguments. Usage: privacy_check <folder> --out <report.json>\n")


def main(argv=None) -> int:
    ap = _Parser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        folder, out = Path(a.folder).resolve(), Path(a.out).resolve()
        if not folder.is_dir():
            print("Not a folder.")
            return 2
        if out.is_relative_to(folder):
            print("--out must be outside the scanned folder.")
            return 2
        total, achados = check_folder(folder)
        if not total:
            print("No files to check (empty or unreadable folder).")
            return 2
        out.write_text(json.dumps({"files": total, "findings": achados}, indent=2) + "\n")
    except OSError:
        print("Could not read the folder or write the report.")
        return 2
    contagem = Counter()
    for x in achados:
        for f in {f if f in CONHECIDOS else "custom key" for f in x["fields"]} or {"-"}:
            contagem[x["kind"], f] += 1
    print(f"{total} files seen.")
    for (kind, campo), n in sorted(contagem.items()):
        print(f"[{kind}] {campo}: {n}")
    if achados:
        print("The paths are in the report. The user opens it; an AI agent must not read it.")
    else:
        print("Nothing found. This does NOT mean the data are anonymized.")
    print(LIMITES)
    return 1 if achados else 0


if __name__ == "__main__":
    sys.exit(main())
