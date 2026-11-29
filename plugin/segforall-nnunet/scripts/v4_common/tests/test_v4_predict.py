"""Testes do predict com zips e casos sinteticos."""
import csv
import json
import zipfile

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from v4_common.predict import inspect_model, prepare_cases, summarize_outputs

BASE = "Dataset105_X/tr__nnUNetPlans__3d_fullres"


def modelo(path, canais=("CT",), ending=".nii.gz", extra=(), falta=(), chk="checkpoint_best.pth"):
    dj = {"channel_names": {str(i): c for i, c in enumerate(canais)}, "labels": {"background": 0, "a": 1, "b": 2}, "file_ending": ending}
    nomes = [f"{BASE}/fold_{k}/{chk}" for k in range(5)]
    nomes += [f"{BASE}/crossval_results_folds_0_1_2_3_4/postprocessing.pkl", f"{BASE}/plans.json"]  # como num zip real (v3: 26 arquivos)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{BASE}/dataset.json", json.dumps(dj))
        for n in [x for x in nomes if not any(f in x for f in falta)] + list(extra):
            z.writestr(n, "x")
    return path


def vol(p, arr, esp=(1.0, 1.0, 1.0)):
    im = sitk.GetImageFromArray(arr); im.SetSpacing(esp); sitk.WriteImage(im, str(p))


def test_le_o_modelo(tmp_path):
    m = inspect_model(modelo(tmp_path / "m.zip"))
    assert (m["dataset_id"], m["trainer"], m["config"], m["folds"], m["checkpoint"]) == (105, "tr", "3d_fullres", [0, 1, 2, 3, 4], "checkpoint_best.pth")
    assert m["model_dir"] == BASE and m["n_files"] == 1 and not m["rgb"]


@pytest.mark.parametrize("kw", [
    {"falta": ("fold_3",)}, {"falta": ("postprocessing.pkl",)}, {"falta": ("plans.json",)}, {"extra": ("../fora.txt",)}, {"extra": ("/abs.txt",)},
    {"extra": ("Dataset106_Y/t__p__2d/dataset.json",)}, {"extra": (f"{BASE}/fold_0/checkpoint_final.pth",)}])
def test_zip_recusado(tmp_path, kw):
    with pytest.raises(ValueError):
        inspect_model(modelo(tmp_path / "m.zip", **kw))


def test_arquivo_que_nao_e_zip(tmp_path):
    (tmp_path / "m.zip").write_text("x")
    with pytest.raises(ValueError):
        inspect_model(tmp_path / "m.zip")


def test_prepara_e_recusa_com_motivo(tmp_path):
    m = inspect_model(modelo(tmp_path / "m.zip"))
    e = tmp_path / "e"; (e / "sub").mkdir(parents=True)
    a = np.zeros((3, 4, 5), np.int16)
    for n in ("bom.nii.gz", "outro_0000.nii.gz", "dup.nii.gz", "dup_0000.nii.gz"):
        vol(e / n, a)
    vol(e / "plano.nii.gz", np.zeros((4, 5), np.int16))
    (e / "ruim.nii.gz").write_bytes(b"x"); (e / "nota.txt").write_text("x")
    ok, nao = prepare_cases(e, m, tmp_path / "d")
    assert ok == ["bom", "outro"] and sorted(p.name for p in (tmp_path / "d").iterdir()) == ["bom_0000.nii.gz", "outro_0000.nii.gz"]
    assert set(nao) == {"dup", "plano.nii.gz", "ruim.nii.gz", "nota.txt", "sub"} or set(nao) == {"dup", "plano", "ruim", "nota.txt", "sub"}
    assert (e / "bom.nii.gz").is_file()
    with pytest.raises(ValueError):
        prepare_cases(e, m, tmp_path / "d")


def test_canais_e_cor(tmp_path):
    dois = inspect_model(modelo(tmp_path / "2.zip", canais=("T1", "T2")))
    e = tmp_path / "e"; e.mkdir()
    for n in ("a_0000", "a_0001", "b_0000"):
        vol(e / f"{n}.nii.gz", np.zeros((3, 4, 5), np.int16))
    ok, nao = prepare_cases(e, dois, tmp_path / "d")
    assert ok == ["a"] and "b" in nao
    for rgb, bom in ((True, "cor"), (False, "cinza")):
        m = inspect_model(modelo(tmp_path / "p.zip", canais=("R", "G", "B") if rgb else ("XR",), ending=".png"))
        p = tmp_path / f"p{rgb}"; p.mkdir()
        Image.new("RGB", (4, 4)).save(p / "cor.png"); Image.new("L", (4, 4)).save(p / "cinza.png")
        assert prepare_cases(p, m, tmp_path / f"d{rgb}")[0] == [bom]


def test_resumo_volumes_revisao_e_saida_ausente(tmp_path):
    m = inspect_model(modelo(tmp_path / "m.zip"))
    p = tmp_path / "pred"; p.mkdir()
    x = np.zeros((10, 10, 10), np.uint8); x[:5] = 1; x[5:] = 2
    vol(p / "a.nii.gz", x, (2.0, 1.0, 1.0)); vol(p / "b.nii.gz", np.zeros_like(x))
    y = np.zeros_like(x); y[0] = 1
    vol(p / "c.nii.gz", y)
    assert summarize_outputs(p, ["a", "b", "c"], m, tmp_path / "out") == ["b", "c"]
    v = list(csv.DictReader(open(tmp_path / "out" / "volumes.csv", encoding="utf-8")))
    assert float(v[0]["a"]) == 1.0 and v[0]["unidade"] == "mL"
    r = {l["caso"]: l["motivo"] for l in csv.DictReader(open(tmp_path / "out" / "review.csv", encoding="utf-8"))}
    assert "vazia" in r["b"] and "b" in r["c"]
    for ids in (["a", "falta"], []):
        with pytest.raises(ValueError):
            summarize_outputs(p, ids, m, tmp_path / "o2")


def test_numero_no_nome_nao_e_canal_quando_ha_um_so(tmp_path):
    m = inspect_model(modelo(tmp_path / "m.zip"))
    e = tmp_path / "e"; e.mkdir()
    for n in ("pac_0001", "pac_0002", "ano_2023"):
        vol(e / f"{n}.nii.gz", np.zeros((3, 4, 5), np.int16))
    vol(e / ".escondido.nii.gz", np.zeros((3, 4, 5), np.int16))
    (e / ".DS_Store").write_text("x"); (e / "._pac_0001.nii.gz").write_text("x")
    ok, nao = prepare_cases(e, m, tmp_path / "d")
    assert ok == ["ano_2023", "pac_0001", "pac_0002"] and set(nao) == {".escondido.nii.gz"}
    assert (tmp_path / "d" / "pac_0001_0000.nii.gz").is_file()


@pytest.mark.parametrize("config,aceitos", [("2d", ["fatia", "plano", "volume"]), ("3d_fullres", ["volume"])])
def test_dimensao_pela_configuracao(tmp_path, config, aceitos):
    m = {**inspect_model(modelo(tmp_path / "m.zip")), "config": config}
    e = tmp_path / "e"; e.mkdir()
    for n, forma in (("plano", (4, 5)), ("fatia", (1, 4, 5)), ("volume", (3, 4, 5))):
        vol(e / f"{n}.nii.gz", np.zeros(forma, np.int16))
    assert prepare_cases(e, m, tmp_path / "d")[0] == aceitos
