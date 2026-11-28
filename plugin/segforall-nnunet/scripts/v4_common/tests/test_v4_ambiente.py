import os
import shutil
import subprocess
import sys
from pathlib import Path

from v4_common import ambiente


def test_faltando_modulo_inexistente():
    assert ambiente.faltando(("numpy", "modulo_que_nao_existe")) == ["modulo_que_nao_existe"]


def test_pip_comando_mapeia_pil():
    cmd = ambiente.pip_comando(["PIL", "SimpleITK"])
    assert "Pillow" in cmd and "SimpleITK" in cmd and "PIL" not in cmd.replace("Pillow", "")


def test_main_retorna_1_quando_falta(monkeypatch, capsys):
    monkeypatch.setattr(ambiente, "faltando", lambda modulos=ambiente.MODULOS: ["SimpleITK"])
    assert ambiente.main() == 1
    assert "pip install" in capsys.readouterr().out


def test_main_retorna_0_quando_completo(monkeypatch):
    monkeypatch.setattr(ambiente, "faltando", lambda modulos=ambiente.MODULOS: [])
    assert ambiente.main() == 0


def test_roda_de_caminho_com_espaco(tmp_path):
    scripts = tmp_path / "pasta com espaco" / "scripts"
    shutil.copytree(Path(ambiente.__file__).parent, scripts / "v4_common",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    r = subprocess.run([sys.executable, "-m", "v4_common.ambiente"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(scripts)})
    assert r.returncode in (0, 1) and "Python" in r.stdout


def test_pip_comando_cita_python_com_espaco(monkeypatch):
    monkeypatch.setattr(sys, "executable", "/pasta com espaco/bin/python")
    assert ambiente.pip_comando(["numpy"]).startswith("'/pasta com espaco/bin/python' -m pip install")


def test_fora_de_venv_propoe_criar_venv(monkeypatch, capsys):
    monkeypatch.setattr(ambiente, "faltando", lambda modulos=ambiente.MODULOS: ["PIL"])
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    assert ambiente.main() == 1
    saida = capsys.readouterr().out
    assert "-m venv" in saida and "bin/python" in saida and "Pillow" in saida


def test_dentro_de_venv_instala_no_proprio_python(monkeypatch, capsys):
    monkeypatch.setattr(ambiente, "faltando", lambda modulos=ambiente.MODULOS: ["PIL"])
    monkeypatch.setattr(sys, "prefix", "/meu/venv")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    ambiente.main()
    assert "-m venv" not in capsys.readouterr().out
