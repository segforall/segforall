"""Testes do train_status com logs sinteticos."""
from datetime import datetime, timezone

import pytest

from v4_common.train_status import failed_steps, fold_status, main


def _log(fold, n, start=0, nome="training_log_2026_1_1_0_0_0.txt", dia="2026-01-01", loss="-0.5"):
    fold.mkdir(parents=True, exist_ok=True)
    lines = []
    for e in range(start, start + n):
        lines += [f"{dia} 10:00:00.0: Epoch {e} ", f"{dia} 10:00:00.0: train_loss {loss} ",
                  f"{dia} 10:00:00.0: Pseudo dice [np.float32(0.5)] ", f"{dia} 10:00:00.0: Epoch time: 36.0 s "]
    (fold / nome).write_text("\n".join(lines) + "\n")


NOW = datetime(2026, 1, 3, 10, 0, tzinfo=timezone.utc)


def test_estados_e_proximo_passo(tmp_path, capsys):
    _log(tmp_path / "fold_0", 10); (tmp_path / "fold_0" / "checkpoint_final.pth").write_bytes(b"")
    _log(tmp_path / "fold_1", 10)
    _log(tmp_path / "fold_2", 4)
    (tmp_path / "fold_3").mkdir()
    s = [fold_status(tmp_path / f"fold_{i}", 10) for i in range(5)]
    assert [x["state"] for x in s] == ["concluido", "sem_checkpoint_final", "incompleto", "nao_iniciado", "nao_iniciado"]
    assert s[2]["epochs"] == 4 and round(s[2]["hours_left"], 2) == 0.06
    assert main([str(tmp_path), "--epochs", "10"], now=NOW) == 0
    out = capsys.readouterr().out
    assert "fold 2" in out.split("Próximo passo")[1] and "--c" in out and "há 48 h" in out
    assert "nenhuma sessão" in out
    for proibido in ("está rodando", "treino parado", "parou"):
        assert proibido not in out


def test_tudo_concluido(tmp_path, capsys):
    for i in range(5):
        _log(tmp_path / f"fold_{i}", 3); (tmp_path / f"fold_{i}" / "checkpoint_final.pth").write_bytes(b"")
    assert main([str(tmp_path), "--epochs", "3"], now=NOW) == 0
    assert "nnUNetv2_find_best_configuration" in capsys.readouterr().out


def test_ultima_linha_entre_sessoes_e_hora_futura(tmp_path, capsys):
    f = tmp_path / "fold_0"
    _log(f, 2, nome="training_log_2026_1_1_9_0_0.txt", dia="2026-01-04")
    _log(f, 2, start=2, nome="training_log_2026_1_1_10_0_0.txt", dia="2026-01-02")
    assert fold_status(f, 10)["last"] == datetime(2026, 1, 4, 10, 0, tzinfo=timezone.utc)
    main([str(tmp_path), "--epochs", "10"], now=NOW)
    assert "há 0 h" in capsys.readouterr().out


def test_log_ilegivel_nao_esconde_os_outros(tmp_path, capsys):
    (tmp_path / "fold_0").mkdir()
    (tmp_path / "fold_0" / "training_log_x.txt").write_bytes(b"\xff\xfe\x00")
    _log(tmp_path / "fold_1", 2)
    assert main([str(tmp_path), "--epochs", "10"], now=NOW) == 1
    out = capsys.readouterr().out
    assert "ilegivel" in out and "fold 1" in out


def test_erro_do_diagnostico_da_codigo_1(tmp_path):
    _log(tmp_path / "fold_0", 3, loss="nan")
    assert main([str(tmp_path)], now=NOW) == 1


def test_registros(tmp_path, capsys):
    r = tmp_path / "registros"; r.mkdir()
    (r / "registro_1.jsonl").write_text(
        '{"ts": "2026-01-01T10:00:00", "step": "a", "status": "failed"}\n'
        '{"ts": "2026-01-01T10:00:00", "step": "b", "status": "failed"}\n')
    (r / "registro_2.jsonl").write_text('{"ts": "2026-01-02T10:00:00", "step": "a", "status": "ok"}\n{"ts": "2026-')
    assert [x["step"] for x in failed_steps(r)] == ["b"]
    _log(tmp_path / "t" / "fold_0", 2)
    assert main([str(tmp_path / "t"), "--records", str(r)], now=NOW) == 1
    assert "b" in capsys.readouterr().out


def test_codigo_2(tmp_path):
    assert main([str(tmp_path)]) == 2
    assert main([str(tmp_path / "nao_existe")]) == 2
    (tmp_path / "fold_0").mkdir()
    assert main([str(tmp_path), "--records", str(tmp_path / "nao_existe")]) == 2


def _proximo(capsys):
    return capsys.readouterr().out.split("Próximo passo: ")[1]


def _concluidos(base, n=3):
    for i in range(5):
        _log(base / f"fold_{i}", n)
        (base / f"fold_{i}" / "checkpoint_final.pth").write_bytes(b"")


def test_parada_antecipada_nao_manda_retomar(tmp_path, capsys):
    _log(tmp_path / "fold_1", 4)
    with (tmp_path / "fold_1" / "training_log_2026_1_1_0_0_0.txt").open("a") as f:
        f.write("2026-01-01 10:00:00.0: Parada antecipada: {'epoca': 4}\n")
    s = fold_status(tmp_path / "fold_1", 10)
    assert s["state"] == "sem_checkpoint_final" and s["hours_left"] is None
    main([str(tmp_path), "--epochs", "10"], now=NOW)
    texto = _proximo(capsys)
    assert texto.startswith("fold(s) 1:") and "Se existir" in texto and "não o retome" in texto


@pytest.mark.parametrize("status", ["failed", "start"])
def test_passo_sem_sucesso_vem_antes_de_avancar(tmp_path, capsys, status):
    _concluidos(tmp_path / "t")
    r = tmp_path / "registros"
    r.mkdir()
    (r / "registro_1.jsonl").write_text('{"ts": "2026-01-01T10:00:00", "step": "validacao_fold3", "status": "%s"}\n' % status)
    main([str(tmp_path / "t"), "--epochs", "3", "--records", str(r)], now=NOW)
    out = capsys.readouterr().out
    texto = out.split("Próximo passo: ")[1]
    assert "validacao_fold3" in texto and "find_best" not in texto
    assert ("[FALHA]" if status == "failed" else "[SEM FIM]") in out


def test_loss_nan_nao_manda_retomar(tmp_path, capsys):
    _log(tmp_path / "fold_0", 3, loss="nan")
    assert main([str(tmp_path), "--epochs", "10"], now=NOW) == 1
    texto = _proximo(capsys)
    assert texto.startswith("fold 0") and "não retome" in texto and "--c" not in texto
