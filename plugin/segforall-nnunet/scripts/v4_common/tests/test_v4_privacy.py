"""Testes do privacy_check, todos com arquivos sinteticos."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pytest, SimpleITK as sitk
from PIL import Image, PngImagePlugin
from v4_common.privacy_check import check_folder

SEGREDO = "Fulano^DeTal"

def run(folder, out):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    return subprocess.run([sys.executable, "-m", "v4_common.privacy_check", str(folder), "--out", str(out)],
                          capture_output=True, text=True, env=env)

def vol(path, meta=None):
    im = sitk.GetImageFromArray(np.zeros((4, 4, 4), np.int16))
    for k, v in (meta or {}).items():
        im.SetMetaData(k, v)
    sitk.WriteImage(im, str(path))

def fields(findings, name):
    return [f for x in findings if x["path"] == name for f in x["fields"]]

@pytest.fixture
def d(tmp_path):
    (tmp_path / "dados").mkdir()
    return tmp_path / "dados"

def test_arquivos_limpos_sem_achado(d, tmp_path):
    for n in ("P001.nii.gz", "P002.nrrd", "P003.mha"):
        vol(d / n)
    Image.new("L", (4, 4)).save(d / "P004.png")
    Image.new("L", (4, 4)).save(d / "P005.jpg")
    Image.new("L", (4, 4)).save(d / "P006.tif")
    r = run(d, tmp_path / "r.json")
    assert r.returncode == 0, r.stdout + (tmp_path / "r.json").read_text()

def test_dicom_com_paciente(d):
    im = sitk.GetImageFromArray(np.zeros((4, 4), np.int16))
    im.SetMetaData("0010|0010", SEGREDO)
    w = sitk.ImageFileWriter(); w.SetFileName(str(d / "a.dcm")); w.Execute(im)
    assert "0010|0010" in " ".join(fields(check_folder(d)[1], "a.dcm"))

def test_nifti_descrip_e_extensao(d):
    vol(d / "a.nii")
    b = bytearray((d / "a.nii").read_bytes())
    b[148:148 + len(SEGREDO)] = SEGREDO.encode(); b[348] = 1
    (d / "a.nii").write_bytes(bytes(b))
    assert {"descrip", "extension"} <= set(fields(check_folder(d)[1], "a.nii"))

@pytest.mark.parametrize("nome", ["a.nrrd", "a.mha"])
def test_metadado_livre(d, nome):
    vol(d / nome, {"PatientName": SEGREDO})
    assert "PatientName" in fields(check_folder(d)[1], nome)

def test_nada_plantado_no_terminal_nem_valor_no_relatorio(d, tmp_path):
    vol(d / "joaosilva_20260101.nrrd", {"ChaveSecretaFulano": SEGREDO})
    info = PngImagePlugin.PngInfo(); info.add_text("NomeNaChave", SEGREDO)
    Image.new("L", (4, 4)).save(d / "b.png", pnginfo=info)
    (d / "ruim.dcm").write_bytes(b"\0" * 128 + b"DICM" + b"lixo")
    (d / "pacientes.csv").write_text(SEGREDO)
    r = run(d, tmp_path / "r.json")
    saida = r.stdout + r.stderr
    assert r.returncode == 1 and "custom key" in saida and "Traceback" not in saida
    for t in (SEGREDO, "joaosilva", "ChaveSecretaFulano", "NomeNaChave", "pacientes", "ruim", str(d)):
        assert t not in saida, t
    texto = (tmp_path / "r.json").read_text()
    assert SEGREDO not in texto and "pacientes.csv" in texto
    kinds = {(x["path"], x["kind"]) for x in json.loads(texto)["findings"]}
    assert {("joaosilva_20260101.nrrd", "name"), ("pacientes.csv", "not_checked"), ("ruim.dcm", "not_checked")} <= kinds

def test_nomes(d):
    for n in ("P001.png", "ct_12-03-1980.png", "id1234567.png", "a@b.com.png"):
        Image.new("L", (4, 4)).save(d / n)
    assert {x["path"] for x in check_folder(d)[1] if x["kind"] == "name"} == {"ct_12-03-1980.png", "id1234567.png", "a@b.com.png"}

def test_corrompidos_e_links_nao_verificados(d):
    for n in ("a.nii.gz", "b.png", "c.dcm", "d.nrrd"):
        (d / n).write_bytes(b"xx")
    (d / "link.png").symlink_to(d / "b.png")
    total, f = check_folder(d)
    assert total == 5 and {x["path"] for x in f if x["kind"] == "not_checked"} == {"a.nii.gz", "b.png", "c.dcm", "d.nrrd", "link.png"}

@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="permissoes")
def test_subpasta_sem_permissao(d):
    (d / "sub").mkdir(); vol(d / "a.nrrd"); (d / "sub").chmod(0)
    try:
        assert ("sub", "not_checked") in {(x["path"], x["kind"]) for x in check_folder(d)[1]}
    finally:
        (d / "sub").chmod(0o755)

def test_codigo_2(d, tmp_path):
    assert run(d, tmp_path / "r.json").returncode == 2
    assert run(tmp_path / "nao_existe", tmp_path / "r.json").returncode == 2
    vol(d / "a.nrrd")
    r = run(d, d / "r.json")
    assert r.returncode == 2 and not (d / "r.json").exists()


def dicom(path, meta):
    im = sitk.GetImageFromArray(np.zeros((4, 4), np.int16))
    for k, v in meta.items():
        im.SetMetaData(k, v)
    w = sitk.ImageFileWriter()
    w.SetFileName(str(path))
    w.Execute(im)


def test_dicom_tag_privada(d):
    dicom(d / "a.dcm", {"0010|0010": "x"})
    b = (d / "a.dcm").read_bytes()
    i = b.index(b"\x10\x00\x10\x00\x02\x00\x00\x00")  # o SimpleITK grava VR implicito: tag, tamanho, valor
    privadas = b"\x09\x00\x10\x00\x06\x00\x00\x00CRIAD " + b"\x09\x00\x01\x10\x0c\x00\x00\x00" + SEGREDO.encode()
    (d / "a.dcm").write_bytes(b[:i] + privadas + b[i:])
    assert "private tag" in fields(check_folder(d)[1], "a.dcm")


@pytest.mark.parametrize("tag", [
    "0008|0012", "0008|0021", "0008|0022", "0008|0023", "0008|0092", "0008|0094", "0008|1010", "0008|1048", "0008|1060",
    "0010|0032", "0010|1005", "0010|1060", "0010|21b0", "0020|0010", "0032|1032", "0040|0006", "0040|a123"])
def test_dicom_outros_campos_de_pessoa_e_data(d, tag):
    valor = "20260101" if tag.startswith("0008|00") else "120000" if tag == "0010|0032" else "Fulano"
    dicom(d / "a.dcm", {tag: valor})
    assert tag in fields(check_folder(d)[1], "a.dcm")


@pytest.mark.parametrize("saida", ["b.nrrd", "b.mha"])
def test_conversao_de_nifti_sem_achado(d, tmp_path, saida):
    vol(tmp_path / "origem.nii.gz")
    sitk.WriteImage(sitk.ReadImage(str(tmp_path / "origem.nii.gz")), str(d / saida))
    assert check_folder(d)[1] == []


@pytest.mark.parametrize("saida", ["b.nrrd", "b.mha"])
def test_conversao_de_nifti_mantem_descrip(d, tmp_path, saida):
    vol(tmp_path / "origem.nii")
    b = bytearray((tmp_path / "origem.nii").read_bytes())
    b[148:148 + len(SEGREDO)] = SEGREDO.encode()
    (tmp_path / "origem.nii").write_bytes(bytes(b))
    sitk.WriteImage(sitk.ReadImage(str(tmp_path / "origem.nii")), str(d / saida))
    assert fields(check_folder(d)[1], saida) == ["ITK_FileNotes", "descrip"]  # o ITK copia o descrip para as duas
