import pytest

from v4_common import guard  # modulo, nao a funcao: o pytest coletaria 'teste_ja_previsto' como teste


def test_not_predicted_until_marked(tmp_path):
    assert not guard.teste_ja_previsto(tmp_path)
    guard.marcar_teste_previsto(tmp_path, sha256="abc")
    assert guard.teste_ja_previsto(tmp_path)


def test_partial_output_of_an_interrupted_run_is_cleaned(tmp_path):
    parcial = tmp_path / "predicoes_teste"
    parcial.mkdir()
    (parcial / "x.nii.gz").write_bytes(b"x")
    guard.limpar_previsao_parcial(tmp_path, parcial, tmp_path / "inexistente")
    assert not parcial.exists()


def test_cleaning_is_refused_once_the_test_was_predicted(tmp_path):
    saida = tmp_path / "predicoes_teste"
    saida.mkdir()
    guard.marcar_teste_previsto(tmp_path)
    with pytest.raises(RuntimeError, match="ja foi previsto"):
        guard.limpar_previsao_parcial(tmp_path, saida)
    assert saida.exists()
