"""Guarda do teste congelado: o teste e previsto uma unica vez; sobras de uma tentativa interrompida sao limpas."""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

MARCA = "teste_previsto.json"


def teste_ja_previsto(res: Path) -> bool:
    return (Path(res) / MARCA).exists()


def marcar_teste_previsto(res: Path, **info) -> None:
    (Path(res) / MARCA).write_text(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **info}, indent=2) + "\n")


def limpar_previsao_parcial(res: Path, *dirs: Path) -> None:
    """Apaga saidas de uma previsao interrompida (ninguem viu resultado); recusa se o teste ja foi previsto."""
    if teste_ja_previsto(res):
        raise RuntimeError("O teste ja foi previsto; nada a limpar e nada a refazer.")
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
