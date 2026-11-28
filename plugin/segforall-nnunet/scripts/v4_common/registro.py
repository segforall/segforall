"""Registro de execucao: um arquivo JSONL por sessao, nunca sobrescreve o de outra sessao."""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path


class Registro:
    def __init__(self, dir: Path, now: Callable[[], datetime] = datetime.now):
        self._now = now
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        stamp = now().strftime("%Y%m%d_%H%M%S")
        n = 1
        while True:
            name = f"registro_{stamp}.jsonl" if n == 1 else f"registro_{stamp}_{n}.jsonl"
            try:
                (dir / name).open("x").close()  # 'x' falha se ja existe: nunca reaproveita arquivo
                break
            except FileExistsError:
                n += 1
        self.path = dir / name

    def log(self, step: str, status: str, **fields) -> None:
        row = {"ts": self._now().isoformat(timespec="seconds"), "step": step, "status": status, **fields}
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
