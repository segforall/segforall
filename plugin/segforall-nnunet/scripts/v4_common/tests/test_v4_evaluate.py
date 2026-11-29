"""Testes do evaluate com mascaras sinteticas."""
import math

import numpy as np
import pytest
from PIL import Image

from v4_common.evaluate import evaluate, summarize, verdict, write_csv

LAB = {"a": 1, "b": 2}


def par(base, cid, gt, pr):
    for nome, arr in (("gt", gt), ("pr", pr)):
        (base / nome).mkdir(exist_ok=True)
        Image.fromarray(np.array(arr, np.uint8)).save(base / nome / f"{cid}.png")


def test_medias_ausentes_e_troca(tmp_path):
    par(tmp_path, "x", [[1, 1, 0, 0]], [[1, 1, 0, 0]])
    par(tmp_path, "y", [[1, 1, 2, 2]], [[2, 2, 2, 2]])
    par(tmp_path, "z", [[0, 0, 0, 0]], [[0, 0, 0, 0]])
    rows = evaluate(tmp_path / "pr", tmp_path / "gt", ["x", "y", "z"], LAB, ".png")
    s = summarize(rows, [(1, 2)])
    assert s["n_casos"] == 3 and s["casos_sem_rotulo"] == 1
    assert s["dice"] == pytest.approx((1 + (0 + 2 / 3) / 2) / 2)
    assert s["por_rotulo"]["b"]["ausentes"] == 2 and s["por_rotulo"]["a"]["sem_hd95"] >= 1
    assert s["troca_lados"] == pytest.approx(2 / 6) and s["piores"][0] == "y"
    write_csv(rows, tmp_path / "r.csv")
    assert (tmp_path / "r.csv").read_text().startswith("caso,rotulo")


def test_previsao_ausente_tamanho_e_lista_vazia(tmp_path):
    par(tmp_path, "x", [[1]], [[1]])
    Image.new("L", (1, 1)).save(tmp_path / "gt" / "falta.png")
    for ids in (["x", "falta"], []):
        with pytest.raises(ValueError):
            evaluate(tmp_path / "pr", tmp_path / "gt", ids, LAB, ".png")
    par(tmp_path, "w", [[1, 1]], [[1]])
    with pytest.raises(ValueError):
        evaluate(tmp_path / "pr", tmp_path / "gt", ["w"], LAB, ".png")


def test_veredito(tmp_path):
    s = {"dice": 0.92, "troca_lados": 0.01}
    assert verdict(s, 0.93, {"test_dice_min": 0.9, "gap_max_dice_vs_cv": 0.03, "side_swap_max": 0.02})[0]
    assert not verdict(s, 0.93, {"test_dice_min": 0.95})[0]
    assert not verdict(s, 0.99, {"gap_max_dice_vs_cv": 0.03})[0]
    for ruim in ({"dice": math.nan}, {"dice": 0.9, "troca_lados": math.nan}, {"dice": 0.9}):
        assert not verdict(ruim, 0.9, {"side_swap_max": 0.5})[0]
    assert not verdict(s, math.nan, {"gap_max_dice_vs_cv": 0.5})[0]
    with pytest.raises(ValueError):
        verdict(s, 0.9, {})


def test_2d_em_nifti_mede_como_2d(tmp_path):
    import SimpleITK as sitk
    gt = np.zeros((20, 20), np.uint8); gt[2:12, 2:12] = 1
    pr = np.zeros_like(gt); pr[2:12, 2:7] = 1
    for nome, a in (("gt", gt), ("pr", pr)):
        for forma, arr in (("plano", a), ("fatia", a[None])):
            (tmp_path / forma / nome).mkdir(parents=True)
            if forma == "plano":
                Image.fromarray(arr).save(tmp_path / forma / nome / "x.png")
            else:
                sitk.WriteImage(sitk.GetImageFromArray(arr), str(tmp_path / forma / nome / "x.nii.gz"))
    a = evaluate(tmp_path / "plano" / "pr", tmp_path / "plano" / "gt", ["x"], {"a": 1}, ".png")[0]
    b = evaluate(tmp_path / "fatia" / "pr", tmp_path / "fatia" / "gt", ["x"], {"a": 1}, ".nii.gz")[0]
    assert b["hd95"] == pytest.approx(a["hd95"])
    with pytest.raises(ValueError, match="ignore"):
        evaluate(tmp_path / "plano" / "pr", tmp_path / "plano" / "gt", ["x"], {"a": 1, "ignore": 2}, ".png")
