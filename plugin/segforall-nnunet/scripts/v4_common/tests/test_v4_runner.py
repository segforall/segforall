from v4_common.runner import rodar


def test_output_of_the_child_process_is_printed_line_by_line(capsys, tmp_path):
    codigo = rodar("echo um; echo dois >&2; echo tres", tmp_path / "logs" / "x.log")
    out = capsys.readouterr().out
    assert codigo == 0 and out.splitlines() == ["um", "dois", "tres"]  # stderr junto, na ordem


def test_exit_code_is_returned_and_the_log_file_keeps_the_output(capsys, tmp_path):
    log = tmp_path / "logs" / "falha.log"
    assert rodar("echo antes; exit 3", log) == 3
    assert log.read_text().splitlines() == ["antes"]
    assert "antes" in capsys.readouterr().out


def test_log_is_appended_not_overwritten(tmp_path):
    log = tmp_path / "x.log"
    rodar("echo a", log)
    rodar("echo b", log)
    assert log.read_text().splitlines() == ["a", "b"]
