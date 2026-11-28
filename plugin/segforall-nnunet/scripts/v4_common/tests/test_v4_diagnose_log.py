from v4_common.diagnose_log import diagnose


def _log(folder, dices, loss="-0.5"):
    lines = []
    for e, d in enumerate(dices):
        lines += [f"2026-01-01 00:00:0{e % 10}.0: Epoch {e} ", f"x: train_loss {loss} ", f"x: val_loss -0.4 ",
                  f"x: Pseudo dice [np.float32({d[0]}), np.float32({d[1]})] ", "x: Epoch time: 20.0 s "]
    (folder / "training_log_2026_1_1_0_0_0.txt").write_text("\n".join(lines) + "\n")


def _codes(f):
    return {x["code"] for x in f}


def test_peak_early_incomplete_and_dead_label(tmp_path):
    curve = [0.5 + 0.4 * min(i, 60) / 60 for i in range(60)] + [0.9 - 0.002 * i for i in range(60)]  # sobe e cai
    _log(tmp_path, [(v, 0.0) for v in curve])
    f = diagnose(tmp_path, planned_epochs=250)
    assert {"incompleto", "pico_cedo", "rotulo_nao_aprendido", "ritmo"} <= _codes(f)


def test_healthy_complete_fold_is_clean(tmp_path):
    _log(tmp_path, [(0.5 + i * 0.001, 0.6 + i * 0.001) for i in range(120)])
    (tmp_path / "checkpoint_final.pth").write_bytes(b"")
    assert _codes(diagnose(tmp_path, planned_epochs=120)) == set()


def test_nan_loss_is_error_and_missing_log(tmp_path):
    _log(tmp_path, [(0.5, 0.5)] * 3, loss="nan")
    assert "loss_nan" in _codes(diagnose(tmp_path))
    assert diagnose(tmp_path / "vazio_inexistente")[0]["code"] == "sem_log"
