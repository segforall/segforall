"""Testes do freeze com dataset sintetico."""
import json

import numpy as np
import pytest
from PIL import Image

from v4_common.freeze import freeze, main, separate_test
from v4_common.split import verify_frozen

CRIT = {"test_dice_min": 0.9}


def dataset(base, n=20, iguais=()):
    d = base / "Dataset101_X"
    (d / "imagesTr").mkdir(parents=True); (d / "labelsTr").mkdir()
    for i in range(n):
        v = iguais[0] if i in iguais else i
        Image.fromarray(np.full((4, 4), v, np.uint8)).save(d / "imagesTr" / f"c{i:02d}_0000.png")
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(d / "labelsTr" / f"c{i:02d}.png")
    (d / "dataset.json").write_text(json.dumps({"channel_names": {"0": "XR"}, "labels": {"background": 0, "x": 1, "y": 2},
                                                "numTraining": n, "file_ending": ".png"}))
    return d


def ler(p):
    return json.loads(p.read_text())


def lado(frozen, cid):
    if cid in frozen["test"]:
        return "teste"
    return next(i for i, f in enumerate(frozen["folds"]) if cid in f["val"])


@pytest.mark.parametrize("seed", range(8))
def test_grupos_nunca_divididos(tmp_path, seed):
    d = dataset(tmp_path, iguais=(3, 7, 11))
    pac = {f"c{i:02d}": f"p{i // 2}" for i in range(20)}
    freeze(d, tmp_path / "f", CRIT, seed=seed, patients=pac)
    fz = ler(tmp_path / "f" / "test_list.json")
    assert len({lado(fz, c) for c in ("c02", "c03", "c06", "c07", "c10", "c11")}) == 1
    assert all(lado(fz, f"c{i:02d}") == lado(fz, f"c{i + 1:02d}") for i in range(0, 20, 2))


def test_arquivos_hash_e_sem_sobrescrever(tmp_path):
    d = dataset(tmp_path)
    info = freeze(d, tmp_path / "f", CRIT)
    f = tmp_path / "f"
    verify_frozen(f / "test_list.json", f / "criteria.json")
    fz = ler(f / "test_list.json")
    assert len(fz["test"]) == 4 and len(fz["folds"]) == 5 and ler(f / "splits_final.json") == fz["folds"]
    assert info["independencia_paciente"] == "NAO verificada" and ler(f / "criteria.json") == CRIT
    antes = (f / "test_list.json").read_bytes()
    with pytest.raises(ValueError):
        freeze(d, f, {"test_dice_min": 0.1})
    assert (f / "test_list.json").read_bytes() == antes


def test_lista_oficial_e_recusas(tmp_path):
    d = dataset(tmp_path, iguais=(1, 2))
    freeze(d, tmp_path / "ok", CRIT, test_ids=["c00", "c05"])
    assert ler(tmp_path / "ok" / "test_list.json")["test"] == ["c00", "c05"]
    for kw in ({"test_ids": ["c01"]}, {"test_ids": ["zz"]}, {"patients": {"c00": "p"}}):
        with pytest.raises(ValueError):
            freeze(d, tmp_path / "x", CRIT, **kw)
    for crit in ({}, {"test_dice_min": 2}, {"outro": 0.5}, {"side_swap_max": 0.1}):
        with pytest.raises(ValueError):
            freeze(d, tmp_path / "x", crit)
    assert not (tmp_path / "x").exists()
    assert main([str(d), "--out", str(tmp_path / "y")]) == 2
    assert main([str(d), "--out", str(tmp_path / "y"), "--max-side-swap", "0.02", "--side-pairs", "1,2"]) == 0


def test_separar_teste_idempotente_e_dataset_alterado(tmp_path):
    d = dataset(tmp_path)
    freeze(d, tmp_path / "f", CRIT)
    fz = ler(tmp_path / "f" / "test_list.json")
    for _ in range(2):
        assert separate_test(d, fz) == {"treino": 16, "teste": 4}
        assert sorted(p.stem for p in (d / "labelsTs").iterdir()) == fz["test"]
        assert len(list((d / "imagesTr").iterdir())) == 16 and ler(d / "dataset.json")["numTraining"] == 16
    (d / "labelsTr" / f"{fz['folds'][0]['val'][0]}.png").unlink()
    with pytest.raises(ValueError):
        separate_test(d, fz)


def test_dataset_colorido_do_convert(tmp_path):
    d = dataset(tmp_path)
    j = ler(d / "dataset.json")
    j["channel_names"] = {"0": "R", "1": "G", "2": "B"}
    (d / "dataset.json").write_text(json.dumps(j))
    for i, p in enumerate(sorted((d / "imagesTr").iterdir())):
        Image.new("RGB", (4, 4), (i, 0, 0)).save(p)
    freeze(d, tmp_path / "f", CRIT)
    assert separate_test(d, ler(tmp_path / "f" / "test_list.json")) == {"treino": 16, "teste": 4}


@pytest.mark.parametrize("pasta", ["imagesTr", "labelsTr"])
def test_conteudo_trocado_com_os_mesmos_ids(tmp_path, pasta):
    d = dataset(tmp_path)
    freeze(d, tmp_path / "f", CRIT)
    fz = ler(tmp_path / "f" / "test_list.json")
    cid = fz["folds"][0]["val"][0]
    Image.fromarray(np.full((4, 4), 1, np.uint8) * 99).save(d / pasta / (f"{cid}_0000.png" if pasta == "imagesTr" else f"{cid}.png"))
    with pytest.raises(ValueError, match="conteudo"):
        separate_test(d, fz)


def test_hash_dos_casos_faz_parte_do_congelamento(tmp_path):
    freeze(dataset(tmp_path), tmp_path / "f", CRIT)
    p = tmp_path / "f" / "test_list.json"
    fz = ler(p)
    fz["casos"][fz["test"][0]] = "0"
    p.write_text(json.dumps(fz))
    with pytest.raises(ValueError):
        verify_frozen(p, tmp_path / "f" / "criteria.json")


def test_rotulo_ignore_recusado(tmp_path):
    d = dataset(tmp_path)
    j = ler(d / "dataset.json")
    j["labels"]["ignore"] = 3
    (d / "dataset.json").write_text(json.dumps(j))
    with pytest.raises(ValueError, match="ignore"):
        freeze(d, tmp_path / "f", CRIT)
