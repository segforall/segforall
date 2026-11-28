"""Roda um comando de shell mostrando a saida na celula (o subprocess.run puro nao mostra no Colab) e guardando em arquivo."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def rodar(cmd: str, log_path: Path | None = None) -> int:
    """Executa cmd, imprime stdout+stderr linha a linha (e acrescenta ao log_path), devolve o codigo de saida."""
    log = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("a")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log:
                log.write(line)
                log.flush()
        return p.wait()
    except KeyboardInterrupt:
        p.kill()  # interromper a celula tambem encerra o treino filho
        raise
    finally:
        if log:
            log.close()
