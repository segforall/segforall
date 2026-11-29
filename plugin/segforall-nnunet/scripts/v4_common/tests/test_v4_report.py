"""Testes do report com resultados sinteticos do freeze e do evaluate."""
import csv
import json
import re

import numpy as np
import pytest
from PIL import Image

from v4_common.evaluate import evaluate, summarize, verdict, write_csv
from v4_common.freeze import freeze
from v4_common.report import main

LAB = {"background": 0, "seio|esq": 1, "raro": 2}


def execucao(base, minimo=0.5):
    d = base / "ds"
    for s in ("imagesTr", "labelsTr"):
        (d / s).mkdir(parents=True)
    for i in range(20):
        Image.fromarray(np.full((6, 6), i, np.uint8)).save(d / "imagesTr" / f"paciente{i:02d}_0000.png")
        m = np.zeros((6, 6), np.uint8); m[:3] = 1
        Image.fromarray(m).save(d / "labelsTr" / f"paciente{i:02d}.png")
    (d / "dataset.json").write_text(json.dumps({"channel_names": {"0": "XR"}, "labels": LAB, "numTraining": 20, "file_ending": ".png"}))
    freeze(d, base / "f", {"test_dice_min": minimo, "gap_max_dice_vs_cv": 0.5})
    ids = json.loads((base / "f" / "test_list.json").read_text())["test"]
    pred = base / "pred"; pred.mkdir()
    for n, cid in enumerate(ids):
        m = np.zeros((6, 6), np.uint8); m[: 3 if n else 1] = 1
        Image.fromarray(m).save(pred / f"{cid}.png")
    rows = evaluate(pred, d / "labelsTr", ids, LAB, ".png")
    av = base / "av"; av.mkdir()
    write_csv(rows, av / "teste_por_caso.csv")
    ts = summarize(rows)
    treino = [c for f in json.loads((base / "f" / "test_list.json").read_text())["folds"] for c in f["val"]]
    rows_cv = evaluate(d / "labelsTr", d / "labelsTr", treino, LAB, ".png")
    write_csv(rows_cv, av / "cv_pos_processado_por_caso.csv")
    cv = summarize(rows_cv)
    ok, linhas = verdict(ts, cv["dice"], {"test_dice_min": minimo, "gap_max_dice_vs_cv": 0.5})
    (av / "cv_resumo.json").write_text(json.dumps(cv))
    (av / "teste_resumo.json").write_text(json.dumps({**ts, "satisfatorio": ok, "criterios": linhas}))
    return base


def rodar(b, lang="pt", out="r", *extra):
    return main(["--frozen", str(b / "f"), "--evaluation", str(b / "av"), "--dataset-json", str(b / "ds" / "dataset.json"),
                 "--lang", lang, "--out", str(b / out), *extra])


@pytest.mark.parametrize("lang,sim,nao,falta,nc", [("pt", "atendido", "NÃO ATENDIDO", "[A PREENCHER]", "não calculável"),
                                                   ("en", "met", "NOT MET", "[TO FILL]", "not computable")])
def test_rascunho_com_criterio_nao_atendido(tmp_path, lang, sim, nao, falta, nc):
    b = execucao(tmp_path, minimo=0.99)
    assert rodar(b, lang) == 0
    textos = {p.name: p.read_text() for p in (b / "r").iterdir()}
    assert set(textos) == {"report.md", "results_per_label.csv", "worst_cases.csv"}
    md = textos["report.md"]
    assert nao in md and falta in md and nc in md and "seio\\|esq" in md and "teste_por_caso.csv" in md
    esperado = f"{json.loads((b / 'av' / 'teste_resumo.json').read_text())['dice']:.4f}"
    assert esperado in md and not any(re.search(r"paciente\d\d", t) for t in textos.values())
    assert ("NÃO VERIFICADA" if lang == "pt" else "NOT VERIFIED") in md


def test_opcoes_e_vereditos(tmp_path):
    b = execucao(tmp_path)
    (b / "v.csv").write_text("caso,motivos,veredito,observacao,revisor\npaciente01,x,erro,,\npaciente02,x,,,\n", encoding="utf-8-sig")
    assert rodar(b, "pt", "r", "--config", "2d", "--epochs", "250", "--trainer", "tr", "--verdicts", str(b / "v.csv")) == 0
    md = (b / "r" / "report.md").read_text()
    assert "2d" in md and "250" in md and "erro: 1" in md and "sem veredito: 1" in md and not re.search(r"paciente\d\d", md)


@pytest.mark.parametrize("estrago", ["dice", "por_rotulo", "veredito", "criterio", "caso_a_menos", "linha_repetida", "csv_editado"])
def test_inconsistencia_nao_grava_nada(tmp_path, estrago):
    b = execucao(tmp_path)
    r = b / "av" / "teste_resumo.json"
    j = json.loads(r.read_text())
    linhas = (b / "av" / "teste_por_caso.csv").read_text().splitlines()
    if estrago == "dice":
        j["dice"] += 0.01
    elif estrago == "por_rotulo":
        j["por_rotulo"]["seio|esq"]["dice"] = 1.0
    elif estrago == "veredito":
        j["satisfatorio"] = not j["satisfatorio"]
    elif estrago == "criterio":
        (b / "f" / "criteria.json").write_text('{"test_dice_min": 0.1}')
    elif estrago == "caso_a_menos":
        linhas = [linhas[0]] + linhas[3:]
    elif estrago == "linha_repetida":
        linhas.append(linhas[-1])
    else:
        linhas = [l.replace(",1.0,", ",0.5,", 1) for l in linhas]
    r.write_text(json.dumps(j))
    (b / "av" / "teste_por_caso.csv").write_text("\n".join(linhas) + "\n")
    assert rodar(b) == 2 and not (b / "r").exists()


def test_nao_sobrescreve_e_arquivo_ausente(tmp_path):
    b = execucao(tmp_path)
    assert rodar(b) == 0
    (b / "r" / "report.md").write_text("editado")
    assert rodar(b) == 2 and (b / "r" / "report.md").read_text() == "editado"
    (b / "av" / "cv_resumo.json").unlink()
    assert rodar(b, out="r2") == 2 and not (b / "r2").exists()


@pytest.mark.parametrize("estrago", ["cv_dice", "cv_caso_a_menos", "n_test", "n_train"])
def test_cv_e_contagens_editadas_recusadas(tmp_path, estrago):
    b = execucao(tmp_path)
    if estrago == "cv_dice":
        p = b / "av" / "cv_resumo.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "dice": 0.8}))
    elif estrago == "cv_caso_a_menos":
        p = b / "av" / "cv_pos_processado_por_caso.csv"
        linhas = p.read_text().splitlines()
        p.write_text("\n".join([linhas[0]] + linhas[3:]) + "\n")
    else:
        p = b / "f" / "freeze_info.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), estrago: 999}))
    assert rodar(b) == 2 and not (b / "r").exists()


def marca(b, **troca):
    sha = json.loads((b / "f" / "test_list.json").read_text())["sha256"]
    p = b / "teste_previsto.json"
    p.write_text(json.dumps({"ts": "2026-01-02T03:04:05", "sha256": sha, "checkpoint": "checkpoint_best.pth", **troca}))
    return str(p)


def test_metodos_dizem_o_que_o_notebook_faz(tmp_path):
    b = execucao(tmp_path)
    assert rodar(b, "en") == 0
    md = (b / "r" / "report.md").read_text()
    for trecho in ("in pixels", "ensemble of the five fold models", "absent from both", "missing from the prediction or the reference",
                   "Test set: drawn at random", "Maximum epochs", "Checkpoint: [TO FILL]", "Early stopping ratio: [TO FILL]",
                   "outside the hash"):
        assert trecho in md, trecho
    assert "millimetres" not in md
    assert rodar(b, "en", "r2", "--predicted", marca(b), "--early-stop", "2") == 0
    md = (b / "r2" / "report.md").read_text()
    assert "checkpoint_best.pth" in md and "2026-01-02" in md and "optimistic" in md and "Early stopping ratio: 2" in md
    assert rodar(b, "en", "r3", "--predicted", marca(b, sha256="x")) == 2 and not (b / "r3").exists()


def test_lista_oficial_nao_vira_sorteio(tmp_path):
    b = execucao(tmp_path)
    ids = json.loads((b / "f" / "test_list.json").read_text())["test"]
    freeze(b / "ds", b / "f2", {"test_dice_min": 0.5}, test_ids=ids)
    assert json.loads((b / "f2" / "freeze_info.json").read_text())["origem_teste"] == "lista oficial"
    p = b / "f" / "freeze_info.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "origem_teste": "lista oficial"}))
    assert rodar(b, "en") == 0
    md = (b / "r" / "report.md").read_text()
    assert "Test set: official list" in md and "drawn at random" not in md
