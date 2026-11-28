from v4_common import calibrar_early_stop


def test_help_mostra_o_uso_e_nao_trata_como_pasta(capsys):
    assert calibrar_early_stop.main(["--help"]) == 0
    saida = capsys.readouterr().out
    assert "Uso:" in saida and "==" not in saida
