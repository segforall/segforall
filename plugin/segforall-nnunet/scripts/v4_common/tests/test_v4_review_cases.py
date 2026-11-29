"""Testes do review_cases com volumes sinteticos."""
import csv

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from v4_common.review_cases import collect_cases, cores, main, render


def vol(path, arr, spacing=(1.0, 1.0, 1.0)):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(spacing)
    sitk.WriteImage(im, str(path))


@pytest.fixture
def base(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    return tmp_path


def caso(base, cid, shape=(8, 16, 16), spacing=(1.0, 1.0, 1.0), mshape=None):
    m = np.zeros(mshape or shape, np.uint8)
    m[2:5, 4:9, 4:9] = 1
    vol(base / "img" / f"{cid}.nrrd", np.arange(np.prod(shape), dtype=np.int16).reshape(shape), spacing)
    vol(base / "lab" / f"{cid}.nrrd", m, spacing)


def relatorio(base, *achados):
    import json
    p = base / "rel.json"
    p.write_text(json.dumps({"findings": [dict(code=c, ids=i, **e) for c, i, e in achados]}))
    return str(p)


def rodar(base, *extra, out="out"):
    return main([str(base / "img"), str(base / "lab"), "--out", str(base / out), *extra])


def test_uniao_inspetor_e_cv():
    rel = {"findings": [{"code": "volume_atipico", "ids": ["P001"], "label": 3}, {"code": "duplicados", "ids": ["P002"]}]}
    c = collect_cases(["P001", "P002", "A_7", "B_7"], rel, {"1": ["seio"], "7": ["caso"], "99": ["caso"]})
    assert set(c) == {"P001", "A_7", "B_7", "99"}
    assert c["P001"]["rotulos"] == [3] and len(c["P001"]["motivos"]) == 2


def test_pagina_planilha_e_imagens(base):
    caso(base, "P001")
    assert rodar(base, "--inspector", relatorio(base, ("lado_trocado", ["P001"], {}))) == 0
    html = (base / "out" / "index.html").read_text()
    assert "P001" in html and "caso_001.png" in html and "<script" not in html and "http" not in html
    assert "radiol" in html and Image.open(base / "out" / "caso_001.png").mode == "RGB"
    linhas = list(csv.DictReader(open(base / "out" / "vereditos.csv", encoding="utf-8-sig")))
    assert list(linhas[0]) == ["caso", "motivos", "veredito", "observacao", "revisor"]
    assert linhas[0]["caso"] == "P001" and linhas[0]["veredito"] == ""


def test_contorno_colorido_e_proporcao(base):
    caso(base, "P001", spacing=(1.0, 1.0, 4.0))
    a = np.array(render(base / "img" / "P001.nrrd", base / "lab" / "P001.nrrd", [1]))
    assert (a.max(axis=2).astype(int) - a.min(axis=2) > 100).any()
    caso(base, "P002")
    b = render(base / "img" / "P002.nrrd", base / "lab" / "P002.nrrd", [1])
    assert a.shape[1] / a.shape[0] < b.width / b.height  # z com 4 mm: planos coronal e sagital mais altos


def test_2d_mascara_vazia_e_imagem_constante(base):
    Image.new("L", (20, 10), 7).save(base / "img" / "a.png")
    Image.new("L", (20, 10), 0).save(base / "lab" / "a.png")
    r = render(base / "img" / "a.png", base / "lab" / "a.png", [])
    assert r.width > r.height
    vol(base / "img" / "v.nrrd", np.zeros((4, 4, 4), np.int16))
    vol(base / "lab" / "v.nrrd", np.zeros((4, 4, 4), np.uint8))
    render(base / "img" / "v.nrrd", base / "lab" / "v.nrrd", [5])


def test_caso_que_nao_desenha_fica_na_lista(base):
    caso(base, "P001")
    caso(base, "P002", mshape=(8, 16, 12))
    (base / "img" / "P003.nrrd").write_bytes(b"x")
    (base / "lab" / "P003.nrrd").write_bytes(b"x")
    (base / "cv.csv").write_text("caso,dice\nP001,0.9\nP004,0.1\nP005,0.9\nP006,0.9\n")
    rel = relatorio(base, ("lado_trocado", ["P001", "P002", "P003"], {}))
    assert rodar(base, "--inspector", rel, "--cv", str(base / "cv.csv")) == 1
    ids = [r["caso"] for r in csv.DictReader(open(base / "out" / "vereditos.csv", encoding="utf-8-sig"))]
    assert sorted(ids) == ["4", "P001", "P002", "P003"]
    assert (base / "out" / "index.html").read_text().count("não desenhado") == 3
    assert len(list((base / "out").glob("*.png"))) == 1


def test_id_hostil_escapado(base):
    cid = '=a <b> & "c"'
    caso(base, cid)
    assert rodar(base, "--inspector", relatorio(base, ("lado_trocado", [cid], {}))) == 0
    html = (base / "out" / "index.html").read_text()
    assert "<b>" not in html and "&lt;b&gt;" in html and 'src="caso_001.png"' in html
    assert list(csv.DictReader(open(base / "out" / "vereditos.csv", encoding="utf-8-sig")))[0]["caso"] == "'" + cid


def test_nao_sobrescreve_nem_grava_no_dataset(base):
    caso(base, "P001")
    rel = relatorio(base, ("lado_trocado", ["P001"], {}))
    assert rodar(base, "--inspector", rel) == 0
    (base / "out" / "vereditos.csv").write_text("preenchido")
    assert rodar(base, "--inspector", rel) == 2
    assert (base / "out" / "vereditos.csv").read_text() == "preenchido"
    assert rodar(base, "--inspector", rel, out="img/r") == 2 and not (base / "img" / "r").exists()


def test_argumentos_e_sem_suspeitos(base):
    caso(base, "P001")
    assert rodar(base) == 2
    assert rodar(base, "--inspector", str(base / "nao.json")) == 2
    assert main([str(base / "x"), str(base / "lab"), "--out", str(base / "o"), "--inspector", relatorio(base)]) == 2
    assert rodar(base, "--inspector", relatorio(base)) == 0 and not (base / "out").exists()


def _coloridos(figura):
    a = np.array(figura).reshape(-1, 3).astype(int)
    return {tuple(p) for p in a[a.max(axis=1) - a.min(axis=1) > 100]}


def test_rotulo_fino_nao_some_em_imagem_grande(base):
    m = np.zeros((2400, 3000), np.uint8)
    m[1001, 10:2000] = 1
    m[10:2000, 1502] = 2
    m[2201:2203, 2501:2503] = 3
    Image.fromarray(np.zeros_like(m)).save(base / "img" / "a.png")
    Image.fromarray(m).save(base / "lab" / "a.png")
    assert len(_coloridos(render(base / "img" / "a.png", base / "lab" / "a.png", [3]))) == 3


def test_uma_cor_por_rotulo(base):
    m = np.zeros((64, 700), np.uint8)
    for v in range(1, 33):
        m[10:30, v * 20:v * 20 + 10] = v
    Image.fromarray(np.zeros_like(m)).save(base / "img" / "a.png")
    Image.fromarray(m).save(base / "lab" / "a.png")
    assert len(_coloridos(render(base / "img" / "a.png", base / "lab" / "a.png", []))) == 32
    assert len(set(cores(list(range(1, 33))).values())) == 32


def test_todos_os_rotulos_apontados_aparecem(base):
    m = np.zeros((40, 40, 40), np.uint8)
    m[5:9, 5:9, 5:9] = 1
    m[30:33, 30:33, 30:33] = 2
    vol(base / "img" / "a.nrrd", np.zeros_like(m, dtype=np.int16))
    vol(base / "lab" / "a.nrrd", m)
    assert len(_coloridos(render(base / "img" / "a.nrrd", base / "lab" / "a.nrrd", [1, 2]))) == 2
    rel = {"findings": [{"code": "volume_atipico", "ids": ["a"], "label": v} for v in (1, 2)]}
    assert collect_cases(["a"], rel, None)["a"]["rotulos"] == [1, 2]


@pytest.mark.parametrize("conteudo", ['{"labels": {}}', "[]", "[1]", '{"findings": [1]}'])
def test_json_que_nao_e_relatorio(base, conteudo):
    caso(base, "P001")
    (base / "x.json").write_text(conteudo)
    assert rodar(base, "--inspector", str(base / "x.json")) == 2
