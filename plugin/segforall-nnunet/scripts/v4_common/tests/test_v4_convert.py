"""Testes do convert com dados sinteticos."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pytest, SimpleITK as sitk
from PIL import Image
from v4_common.convert import main
from v4_common.convert_read import Recusa, read_image, read_mask


def vol(path, arr, spacing=(1.0, 1.0, 2.0), origin=(0.0, 0.0, 0.0), direction=None, meta=None):
    im = sitk.GetImageFromArray(arr, isVector=arr.ndim == 4)
    im.SetSpacing(spacing); im.SetOrigin(origin)
    if direction:
        im.SetDirection(direction)
    for k, v in (meta or {}).items():
        im.SetMetaData(k, v)
    sitk.WriteImage(im, str(path))


def dicom_serie(folder, z=(0.0, 2.0, 4.0), uid="1.2.3", modality="CT", extra=lambda i: {}):
    folder.mkdir(exist_ok=True)
    w = sitk.ImageFileWriter(); w.KeepOriginalImageUIDOn()
    for i, pos in enumerate(z):
        s = sitk.GetImageFromArray(np.full((4, 5), i * 10, np.int16))
        for k, v in {"0020|000e": uid, "0020|000d": "1.2", "0008|0060": modality, "0020|0032": f"0\\0\\{pos}",
                     "0020|0037": "1\\0\\0\\0\\1\\0", "0028|0030": "1\\1", "0020|0013": str(i), "0010|0010": "Fulano^DeTal",
                     "0008|0018": f"{uid}.{i}", **extra(i)}.items():
            s.SetMetaData(k, v)
        w.SetFileName(str(folder / f"{uid}_{i}.dcm")); w.Execute(s)


SEG = {"Segment0_Name": "liver", "Segment0_LabelValue": "1", "Segment0_Layer": "0",
       "Segment1_Name": "spleen", "Segment1_LabelValue": "2", "Segment1_Layer": "0"}


@pytest.fixture
def base(tmp_path):
    (tmp_path / "img").mkdir(); (tmp_path / "lab").mkdir()
    return tmp_path


def scan(b, work="work"):
    return main(["scan", str(b / "img"), str(b / "lab"), "--out", str(b / work)])


def mapa(b):
    return json.loads((b / "work" / "mapping.json").read_text())


def test_scan_lista_todas_as_fontes_sem_preencher(base):
    for c in ("a", "b", "c"):
        vol(base / "img" / f"{c}.nrrd", np.zeros((3, 4, 5), np.int16))
    m = np.zeros((3, 4, 5), np.uint8); m[0, 0, 0] = 1
    vol(base / "lab" / "a.nrrd", m)
    vol(base / "lab" / "b.seg.nrrd", m, meta=SEG)
    (base / "lab" / "c").mkdir(); vol(base / "lab" / "c" / "kidney.nrrd", m * 255)
    assert scan(base) == 0
    j = mapa(base)
    assert set(j["labels"]) == {"value:0", "value:1", "segment:liver", "segment:spleen", "structure:kidney"}
    assert all(v == {"name": "", "number": None} for v in j["labels"].values())
    assert j["modality"] == "" and j["on_overlap"] == "refuse" and j["exclude"] == []
    f = json.loads((base / "work" / "files.json").read_text())["cases"]
    assert list(f) == ["case_001", "case_002", "case_003"] and f["case_002"]["mask"].endswith("b.seg.nrrd")


def test_cores_e_paleta_2d(base):
    Image.new("L", (6, 4)).save(base / "img" / "a.png"); Image.new("L", (6, 4)).save(base / "img" / "b.png")
    rgb = np.zeros((4, 6, 3), np.uint8); rgb[1, 1] = (255, 0, 0)
    Image.fromarray(rgb).save(base / "lab" / "a.png")
    p = Image.new("P", (6, 4)); p.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762); p.putpixel((2, 2), 1); p.save(base / "lab" / "b.png")
    assert scan(base) == 0
    assert set(mapa(base)["labels"]) == {"color:0,0,0", "color:255,0,0"}  # paleta vale pela cor que se ve


def test_serie_dicom(base):
    dicom_serie(base / "s")
    r = read_image(base / "s")
    assert r["array"].shape == (3, 4, 5) and r["array"][2, 0, 0] == 20 and r["geometry"][0][2] == 2.0


@pytest.mark.parametrize("caso", ["irregular", "duas", "rtstruct", "uma_fatia", "arquivo_a_mais"])
def test_serie_dicom_recusada(base, caso):
    s = base / "s"
    dicom_serie(s, z=(0.0, 2.0, 7.0) if caso == "irregular" else (0.0,) if caso == "uma_fatia" else (0.0, 2.0, 4.0),
                modality="RTSTRUCT" if caso == "rtstruct" else "CT")
    if caso == "duas":
        dicom_serie(s, uid="1.2.4")
    if caso == "arquivo_a_mais":
        (s / "nota.txt").write_text("x")
    with pytest.raises(Recusa):
        read_image(s)


@pytest.mark.parametrize("nome", ["a.dcm", "a.json", "a.txt"])
def test_mascara_nao_suportada(base, nome):
    (base / "lab" / nome).write_text("{}")
    with pytest.raises(Recusa, match="não suportad"):
        read_mask(base / "lab" / nome)


def test_mascaras_recusadas(base):
    Image.new("RGBA", (4, 4), (255, 0, 0, 100)).save(base / "lab" / "alfa.png")
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(base / "lab" / "imagem.png")
    vol(base / "lab" / "extra.seg.nrrd", np.full((2, 2, 2), 9, np.uint8), meta=SEG)
    for n in ("alfa.png", "imagem.png", "extra.seg.nrrd"):
        with pytest.raises(Recusa):
            read_mask(base / "lab" / n)


def test_terminal_sem_nomes_e_codigos(base):
    (base / "img" / "joaosilva.nrrd").write_bytes(b"x"); (base / "lab" / "joaosilva.nrrd").write_bytes(b"x")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    r = subprocess.run([sys.executable, "-m", "v4_common.convert", "scan", str(base / "img"), str(base / "lab"), "--out",
                        str(base / "work")], capture_output=True, text=True, env=env)
    saida = r.stdout + r.stderr
    assert r.returncode == 1 and "case_001" in saida
    for t in ("joaosilva", str(base), "Traceback"):
        assert t not in saida
    assert "joaosilva" not in (base / "work" / "mapping.json").read_text()
    assert scan(base) == 2
    assert main(["scan", str(base / "img"), str(base / "lab"), "--out", str(base / "img" / "w")]) == 2
    assert main(["scan", str(base / "x"), str(base / "lab"), "--out", str(base / "w2")]) == 2


def preencher(b, nomes, modality="CT", **extra):
    j = mapa(b)
    for k, (nome, numero) in nomes.items():
        j["labels"][k] = {"name": nome, "number": numero}
    j.update(modality=modality, **extra)
    (b / "work" / "mapping.json").write_text(json.dumps(j))


def run(b, out="ds"):
    return main(["run", str(b / "work"), "--out", str(b / out)])


def ler(p):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(p)))


def test_recorte_obliquo_vai_para_o_voxel_certo_e_sem_metadados(base):
    d = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    vol(base / "img" / "a.nrrd", np.zeros((6, 7, 8), np.int16), (0.5, 0.7, 2.0), (10.0, 20.0, 30.0), d, meta={"PatientName": "Fulano"})
    ref = sitk.ReadImage(str(base / "img" / "a.nrrd"))
    m = np.ones((2, 2, 2), np.uint8)
    vol(base / "lab" / "a.seg.nrrd", m, (0.5, 0.7, 2.0), ref.TransformIndexToPhysicalPoint((3, 2, 1)), d,
        meta={**SEG, "Segment1_LabelValue": "2"})
    assert scan(base) == 0
    preencher(base, {"segment:liver": ("liver", 1), "segment:spleen": ("spleen", 2)})
    assert run(base) == 0
    lab = ler(base / "ds" / "labelsTr" / "case_001.nii.gz")
    esperado = np.zeros((6, 7, 8), np.uint8); esperado[1:3, 2:4, 3:5] = 1
    assert np.array_equal(lab, esperado)
    out = sitk.ReadImage(str(base / "ds" / "imagesTr" / "case_001_0000.nii.gz"))
    assert np.allclose(out.GetOrigin(), ref.GetOrigin(), atol=1e-4) and "PatientName" not in out.GetMetaDataKeys()
    assert json.loads((base / "ds" / "dataset.json").read_text()) == {
        "channel_names": {"0": "CT"}, "labels": {"background": 0, "liver": 1, "spleen": 2}, "numTraining": 1, "file_ending": ".nii.gz"}


@pytest.mark.parametrize("defeito", ["meio_voxel", "espacamento", "fora", "2d_tamanho"])
def test_geometria_recusada(base, defeito):
    m = np.ones((2, 2, 2), np.uint8)
    if defeito == "2d_tamanho":
        Image.new("L", (6, 4)).save(base / "img" / "a.png"); Image.new("L", (5, 4)).save(base / "lab" / "a.png")
    else:
        vol(base / "img" / "a.nrrd", np.zeros((4, 4, 4), np.int16), (1, 1, 1))
        kw = {"meio_voxel": {"spacing": (1, 1, 1), "origin": (0.5, 0, 0)}, "espacamento": {"spacing": (2, 1, 1)},
              "fora": {"spacing": (1, 1, 1), "origin": (3, 0, 0)}}[defeito]
        vol(base / "lab" / "a.nrrd", m, **kw)
    assert scan(base) == 0
    preencher(base, {k: ("x", 1) if k != "value:0" else ("background", 0) for k in mapa(base)["labels"]})
    assert run(base) == 1 and not (base / "ds" / "dataset.json").exists()


def test_sobreposicao(base):
    vol(base / "img" / "a.nrrd", np.zeros((2, 2, 2), np.int16)); (base / "lab" / "a").mkdir()
    um = np.ones((2, 2, 2), np.uint8)
    vol(base / "lab" / "a" / "x.nrrd", um); vol(base / "lab" / "a" / "y.nrrd", um)
    assert scan(base) == 0
    preencher(base, {"structure:x": ("x", 2), "structure:y": ("y", 1)})
    assert run(base) == 1
    preencher(base, {}, on_overlap="higher_wins")
    assert run(base, "ds2") == 0 and (ler(base / "ds2" / "labelsTr" / "case_001.nii.gz") == 2).all()


@pytest.mark.parametrize("nomes,modality", [
    ({"value:0": ("background", 0)}, "CT"),
    ({"value:0": ("background", 0), "value:1": ("x", 2)}, "CT"),
    ({"value:0": ("background", 0), "value:1": ("", 1)}, "CT"),
    ({"value:0": ("background", 0), "value:1": ("x", 1)}, "")])
def test_mapeamento_invalido(base, nomes, modality):
    vol(base / "img" / "a.nrrd", np.zeros((2, 2, 2), np.int16))
    m = np.zeros((2, 2, 2), np.uint8); m[0] = 1; vol(base / "lab" / "a.nrrd", m)
    scan(base); preencher(base, nomes, modality)
    assert run(base) == 2 and not (base / "ds").exists()


def test_caso_sem_par_recusa_tudo_ate_excluir(base):
    for n in ("a", "b"):
        Image.new("L", (4, 4)).save(base / "img" / f"{n}.png")
    Image.new("L", (4, 4), 0).save(base / "lab" / "a.png"); Image.new("L", (4, 4), 0).save(base / "lab" / "z.png")
    assert scan(base) == 1
    preencher(base, {"value:0": ("background", 0)}, "XR")
    assert run(base) == 1 and not (base / "ds" / "dataset.json").exists()
    preencher(base, {}, "XR", exclude=["case_002", "case_003"])
    assert run(base, "ds2") == 0 and json.loads((base / "ds2" / "dataset.json").read_text())["numTraining"] == 1
    assert run(base, "ds2") == 2


def test_valor_novo_depois_do_scan_e_cor_2d(base):
    Image.new("RGB", (4, 4), (9, 9, 9)).save(base / "img" / "a.png"); Image.new("L", (4, 4), 0).save(base / "lab" / "a.png")
    scan(base); preencher(base, {"value:0": ("background", 0)}, "XR")
    assert run(base) == 0 and len(list((base / "ds" / "imagesTr").iterdir())) == 3
    Image.new("L", (4, 4), 7).save(base / "lab" / "a.png")
    assert run(base, "ds2") == 1


def remendar(arquivo, tag, antigo, novo):
    """Troca o valor de uma tag num DICOM de VR implicito: tag, tamanho em 4 bytes, valor."""
    b = arquivo.read_bytes()
    velho = tag + len(antigo).to_bytes(4, "little") + antigo
    assert velho in b
    arquivo.write_bytes(b.replace(velho, tag + len(novo).to_bytes(4, "little") + novo))


def test_rescale_diferente_por_corte_nao_trunca(base):
    dicom_serie(base / "s", extra=lambda i: {"0028|1052": "0", "0028|1053": "1"})
    remendar(base / "s" / "1.2.3_2.dcm", b"\x28\x00\x53\x10", b"1 ", b"2000.5")
    cortes = [sitk.GetArrayFromImage(sitk.ReadImage(str(base / "s" / f"1.2.3_{i}.dcm")))[0] for i in range(3)]
    assert cortes[2][0, 0] == 40010
    assert np.allclose(read_image(base / "s")["array"], np.stack(cortes))


@pytest.mark.parametrize("tag,antigo,novo", [
    (b"\x20\x00\x37\x00", b"1\\0\\0\\0\\1\\0 ", b"0\\1\\0\\1\\0\\0 "), (b"\x28\x00\x30\x00", b"1\\1 ", b"2\\2 ")])
def test_serie_com_orientacao_ou_pixel_diferente_recusada(base, tag, antigo, novo):
    dicom_serie(base / "s")
    remendar(base / "s" / "1.2.3_1.dcm", tag, antigo, novo)
    with pytest.raises(Recusa, match="diferentes"):
        read_image(base / "s")


@pytest.mark.parametrize("mascara", [False, True])
def test_rotacao_exif_recusada(base, mascara):
    im = Image.new("L", (8, 8))
    exif = Image.Exif(); exif[0x0112] = 6
    im.save(base / "a.jpg", exif=exif)
    with pytest.raises(Recusa, match="rotação"):
        (read_mask if mascara else read_image)(base / "a.jpg")


@pytest.mark.parametrize("modality", ["TC", "ct", "Ct"])
def test_modalidade_de_tomografia_precisa_ser_CT(base, modality, capsys):
    Image.new("L", (4, 4)).save(base / "img" / "a.png"); Image.new("L", (4, 4), 0).save(base / "lab" / "a.png")
    scan(base); preencher(base, {"value:0": ("background", 0)}, modality)
    assert run(base) == 2 and "CT" in capsys.readouterr().out
