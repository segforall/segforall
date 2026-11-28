import json
from datetime import datetime

from v4_common.registro import Registro


def at(h, m, s):
    return lambda: datetime(2026, 11, 20, h, m, s)


def test_two_sessions_never_share_a_file(tmp_path):
    a = Registro(tmp_path, now=at(10, 0, 0))
    a.log("treino", "ok", fold=0)
    before = a.path.read_text()
    b = Registro(tmp_path, now=at(10, 0, 1))
    b.log("treino", "ok", fold=1)
    assert a.path != b.path
    assert a.path.read_text() == before


def test_same_second_gets_a_distinct_file(tmp_path):
    a = Registro(tmp_path, now=at(10, 0, 0))
    b = Registro(tmp_path, now=at(10, 0, 0))
    assert a.path != b.path
    assert b.path.name.endswith("_2.jsonl")


def test_log_appends_valid_json_lines(tmp_path):
    r = Registro(tmp_path, now=at(10, 0, 0))
    r.log("a", "ok", x=1)
    r.log("b", "failed", erro="boom")
    rows = [json.loads(line) for line in r.path.read_text().splitlines()]
    assert [(x["step"], x["status"]) for x in rows] == [("a", "ok"), ("b", "failed")]
    assert rows[0]["x"] == 1 and "ts" in rows[0]
