"""Calibra a razao do early stop: reconstroi a curva suavizada de cada fold a partir dos training_log_*.txt e roda o replay.

Uso: python -m v4_common.calibrar_early_stop <pasta_do_trainer> [<pasta_do_trainer> ...]
(pasta_do_trainer contem fold_0..fold_4; folds com menos de 100 epocas sao ignorados.)
A curva e recalculada do pseudo Dice medio por epoca (media ignorando nan, EMA 0,9/0,1 como o nnU-Net); sessoes retomadas com --c
sobrescrevem as epocas repetidas. E uma reconstrucao: confira contra o `ema_fg_dice` do checkpoint quando houver.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from .early_stop import replay

_NUM = re.compile(r"(?<![\w.])-?\d+\.?\d*(?:e-?\d+)?(?![\w.])|nan")


def ema_from_logs(fold_dir: Path) -> list[float]:
    per_epoch = {}
    for f in sorted(Path(fold_dir).glob("training_log_*.txt")):
        for e, d in re.findall(r"Epoch (\d+)\s*\n(?:.*\n)*?.*?Pseudo dice \[(.*?)\]", f.read_text()):
            vals = [float(x) for x in _NUM.findall(re.sub(r"np\.float\d+\(", "(", d))]
            vals = [v for v in vals if not math.isnan(v)]
            if vals:
                per_epoch[int(e)] = sum(vals) / len(vals)
    out, ema = [], None
    for k in sorted(per_epoch):
        ema = per_epoch[k] if ema is None else 0.9 * ema + 0.1 * per_epoch[k]
        out.append(ema)
    return out


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args or {"-h", "--help"} & set(args):
        print(__doc__)
        return 0
    for trainer in args:
        print("==", Path(trainer).name)
        for k in range(5):
            c = ema_from_logs(Path(trainer) / f"fold_{k}")
            if len(c) < 100:
                print(f" fold {k}: {len(c)} epocas, ignorado")
                continue
            pico = max(range(len(c)), key=c.__getitem__) + 1
            rows = " | ".join(f"x{r['razao']}: para {r['para_em']} (-{r['economiza_pct']}%, perde {r['perda_vs_melhor']})" for r in replay(c))
            print(f" fold {k}: {len(c)} ep, pico {pico}, fim-pico {c[-1] - max(c):+.4f} | {rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
