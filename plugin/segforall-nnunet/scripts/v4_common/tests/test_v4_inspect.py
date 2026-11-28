import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

from v4_common.inspect_dataset import inspect_dataset, main


def _codes(report, level=None):
    return {f["code"] for f in report["findings"] if level in (None, f["level"])}


def _png(path, arr, mode="L"):
    Image.fromarray(arr.astype(np.uint8), mode).save(path)


@pytest.fixture
def d2(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        _png(tmp_path / "img" / f"c{i}_0000.png", rng.integers(0, 255, (8, 8)))
        m = np.zeros((8, 8))
        m[2:4, 2:4] = 1
        _png(tmp_path / "lab" / f"c{i}.png", m)
    return tmp_path


def test_clean_2d(d2):
    r = inspect_dataset(d2 / "img", d2 / "lab", declared_labels={"background": 0, "tooth": 1})
    assert r["n_cases"] == 4 and r["findings"] == [] and r["labels_present"] == [0, 1]


def test_duplicates_missing_mask_size_and_empty(d2):
    shutil_copy = lambda a, b: (d2 / b).write_bytes((d2 / a).read_bytes())
    shutil_copy("img/c0_0000.png", "img/c9_0000.png")  # imagem identica a c0
    _png(d2 / "lab" / "c9.png", np.zeros((8, 8)))  # mascara vazia
    (d2 / "lab" / "c1.png").unlink()  # mascara ausente
    _png(d2 / "lab" / "c2.png", np.ones((4, 4)))  # tamanho diferente
    r = inspect_dataset(d2 / "img", d2 / "lab")
    assert {"duplicados", "mascara_ausente", "tamanho_diferente"} <= _codes(r, "erro")
    assert "mascara_vazia" in _codes(r, "aviso")
    dup = next(f for f in r["findings"] if f["code"] == "duplicados")
    assert set(dup["ids"]) == {"c0", "c9"}


def test_mask_255_and_undeclared_labels(d2):
    m = np.zeros((8, 8))
    m[1:3, 1:3] = 255
    _png(d2 / "lab" / "c3.png", m)
    r = inspect_dataset(d2 / "img", d2 / "lab", declared_labels={"background": 0, "tooth": 1})
    assert "rotulos_nao_declarados" in _codes(r, "erro")
    assert 255 in next(f for f in r["findings"] if f["code"] == "rotulos_nao_declarados")["values"]


def test_rgba_alpha_is_error(d2):
    a = np.zeros((8, 8, 4), np.uint8)
    a[..., 3] = 255
    a[0, 0, 3] = 0
    _png(d2 / "lab" / "c0.png", a, "RGBA")
    assert "mascara_com_alfa" in _codes(inspect_dataset(d2 / "img", d2 / "lab"), "erro")


def _nii(path, arr, spacing=(1, 1, 1), origin=(0, 0, 0)):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(spacing)
    im.SetOrigin(origin)
    sitk.WriteImage(im, str(path))
    return im


def test_3d_header_gap_and_spacing(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    rng = np.random.default_rng(1)
    for i in range(3):
        _nii(tmp_path / "img" / f"p{i}_0000.nii.gz", rng.integers(0, 100, (4, 5, 6)).astype(np.int16), spacing=(1, 1, 1 + i))
        m = np.zeros((4, 5, 6), np.uint8)
        m[1:3, 1:3, 1:3] = 1
        _nii(tmp_path / "lab" / f"p{i}.nii.gz", m, spacing=(1, 1, 1 + i), origin=(0, 0, 5.0 if i == 1 else 0))
    r = inspect_dataset(tmp_path / "img", tmp_path / "lab")
    gap = [f for f in r["findings"] if f["code"] == "cabecalho_diferente"]
    assert [f["ids"] for f in gap] == [["p1"]]
    assert "espacamento_heterogeneo" in _codes(r, "aviso")
    assert _codes(r, "erro") == set()


def test_main_exit_code_and_report(d2, tmp_path, capsys):
    out = tmp_path / "rel.json"
    assert main([str(d2 / "img"), str(d2 / "lab"), "--out", str(out)]) == 0
    assert out.exists()
    (d2 / "lab" / "c0.png").unlink()
    assert main([str(d2 / "img"), str(d2 / "lab")]) == 1
    assert "mascara_ausente" in capsys.readouterr().out


def test_declared_from_json_both_formats(tmp_path):
    from v4_common.inspect_dataset import declared_from_json

    (tmp_path / "v2.json").write_text('{"labels": {"background": 0, "tooth": 1}}')
    (tmp_path / "msd.json").write_text('{"labels": {"0": "background", "1": "Anterior"}}')
    assert set(declared_from_json(tmp_path / "v2.json").values()) == {0, 1}
    assert set(declared_from_json(tmp_path / "msd.json").values()) == {0, 1}


def test_mask_that_is_a_cutout_image(d2):
    rng = np.random.default_rng(3)
    _png(d2 / "lab" / "c1.png", rng.integers(0, 200, (8, 8)))  # mascara com muitos valores = imagem recortada
    assert "mascara_parece_imagem" in _codes(inspect_dataset(d2 / "img", d2 / "lab"), "erro")


def _vol(path, arr):
    sitk.WriteImage(sitk.GetImageFromArray(arr.astype(np.float32)), str(path))


def test_flipped_mask_is_flagged_and_aligned_is_not(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    rng = np.random.default_rng(1)
    for cid, flip in (("ok", False), ("bad", True)):
        img = rng.normal(0, 1, (12, 12, 12))
        img[1:4, 3:9, 3:9] += 20  # estrutura brilhante perto da borda em z
        m = np.zeros((12, 12, 12))
        m[1:4, 3:9, 3:9] = 1
        _vol(tmp_path / "img" / f"{cid}_0000.nii.gz", img)
        _vol(tmp_path / "lab" / f"{cid}.nii.gz", m[::-1] if flip else m)
    f = next(f for f in inspect_dataset(tmp_path / "img", tmp_path / "lab")["findings"] if f["code"] == "alinhamento_suspeito")
    assert f["ids"] == ["bad"] and "inversao_eixo0" in f["axes"]["bad"]


def test_lateral_labels_detected_in_2d(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    rng = np.random.default_rng(2)
    for i in range(5):
        _png(tmp_path / "img" / f"c{i}_0000.png", rng.integers(0, 255, (16, 16)))
        m = np.zeros((16, 16))
        m[4:8, 1:4] = 1  # lado esquerdo
        m[4:8, 12:15] = 2  # lado direito
        m[10:14, 6:10] = 3  # centro
        _png(tmp_path / "lab" / f"c{i}.png", m)
    f = next(f for f in inspect_dataset(tmp_path / "img", tmp_path / "lab")["findings"] if f["code"] == "rotulos_laterais")
    assert set(f["offsets"]) == {1, 2}


def test_volume_outlier_and_swapped_side(tmp_path):
    (tmp_path / "img").mkdir()
    (tmp_path / "lab").mkdir()
    rng = np.random.default_rng(3)
    for i in range(12):
        _png(tmp_path / "img" / f"c{i}_0000.png", rng.integers(0, 255, (20, 20)))
        m = np.zeros((20, 20))
        left, right = (1, 2) if i != 5 else (2, 1)  # c5: lados trocados
        m[4:10, 2:6] = left
        m[4:10, 14:18] = right
        if i == 6:
            m[4:10, 2:6] = 0
            m[4, 2] = 1  # c6: rotulo 1 quase vazio
        _png(tmp_path / "lab" / f"c{i}.png", m)
    r = inspect_dataset(tmp_path / "img", tmp_path / "lab")
    got = {f["code"]: f["ids"] for f in r["findings"]}
    assert got["volume_atipico"] == ["c6"] and got["lado_trocado"] == ["c5"]


def test_shift_and_axis_swap_are_flagged(tmp_path):
    from v4_common.inspect_dataset import misalignments

    rng = np.random.default_rng(4)
    img = rng.normal(0, 1, (16, 16, 16))
    img[2:8, 3:6, 8:11] += 20  # blob que nao e simetrico entre eixos
    m = np.zeros((16, 16, 16))
    m[2:8, 3:6, 8:11] = 1
    assert misalignments(img, m) == []
    assert misalignments(img, np.roll(m, 3, axis=2)) and misalignments(img, m.swapaxes(1, 2))
