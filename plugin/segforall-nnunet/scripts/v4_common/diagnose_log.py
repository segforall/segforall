"""Diagnostico de um fold a partir dos training_log_*.txt do nnU-Net (fase 6 da skill): relata, nunca mexe.

Uso: python -m v4_common.diagnose_log <pasta_do_fold> [--epochs 250]
Saida 1 se houver [ERRO]. Cada achado e uma pista para olhar o log, nao um veredito.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path

from .calibrar_early_stop import ema_from_logs

PEAK_DROP = 0.02  # queda do pico ate o fim do EMA acima da qual o treino longo demais e provavel
DEAD_LABEL = 0.05  # pseudo Dice medio de um rotulo nas ultimas 10 epocas abaixo disso = rotulo nao aprendido


def diagnose(fold_dir: Path, planned_epochs: int = 250) -> list[dict]:
    fold_dir = Path(fold_dir)
    logs = sorted(fold_dir.glob("training_log_*.txt"))
    if not logs:
        return [{"level": "erro", "code": "sem_log", "msg": "nenhum training_log_*.txt na pasta"}]
    text = "\n".join(f.read_text() for f in logs)
    out = []

    def add(level, code, msg):
        out.append({"level": level, "code": code, "msg": msg})

    ema = ema_from_logs(fold_dir)
    done = len(ema)
    if len(logs) > 1:
        add("info", "sessoes", f"{len(logs)} sessoes de log (treino retomado com --c ou maquina trocada)")
    if done < planned_epochs and not (fold_dir / "checkpoint_final.pth").exists():
        add("aviso", "incompleto", f"{done} de {planned_epochs} epocas e sem checkpoint_final.pth: retome com --c, nunca reinicie o fold")
    if re.search(r"(train|val)_loss\s+-?nan", text, re.I):
        add("erro", "loss_nan", "loss nan no log: treino divergiu; reduza a taxa de aprendizado ou confira os dados")
    times = [float(x) for x in re.findall(r"Epoch time: ([\d.]+) s", text)]
    if times and done < planned_epochs:
        add("info", "ritmo", f"mediana {statistics.median(times):.1f} s/epoca; faltam cerca de {(planned_epochs - done) * statistics.median(times) / 3600:.1f} h")
    if done >= 50:
        peak = max(range(done), key=ema.__getitem__) + 1
        if ema[-1] < ema[peak - 1] - PEAK_DROP and peak < 0.8 * done:
            add("aviso", "pico_cedo", f"EMA do pseudo Dice com pico na epoca {peak} e {ema[peak - 1] - ema[-1]:.3f} abaixo no fim: use checkpoint_best; considere trainer mais curto")
    rows = [[float(x) for x in re.findall(r"-?\d+\.\d+|nan", re.sub(r"np\.float\d+\(", "(", d))] for d in re.findall(r"Pseudo dice \[(.*?)\]", text)][-10:]
    if rows:
        for i in range(len(rows[-1])):
            v = [r[i] for r in rows if i < len(r) and not math.isnan(r[i])]
            if v and sum(v) / len(v) < DEAD_LABEL:
                add("aviso", "rotulo_nao_aprendido", f"rotulo {i + 1}: pseudo Dice medio {sum(v) / len(v):.3f} nas ultimas 10 epocas (rotulo raro, trocado ou anotacao errada?)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fold_dir")
    ap.add_argument("--epochs", type=int, default=250)
    a = ap.parse_args(argv)
    findings = diagnose(Path(a.fold_dir), a.epochs)
    for f in findings:
        print(f"[{f['level'].upper()}] {f['code']}: {f['msg']}")
    if not findings:
        print("nada de anormal no log")
    return 1 if any(f["level"] == "erro" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
