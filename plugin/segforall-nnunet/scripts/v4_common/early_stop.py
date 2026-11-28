"""Parada antecipada relativa: para quando as epocas feitas passam de RAZAO vezes a epoca do melhor pseudo Dice suavizado.

Sem numero fixo de paciencia: o treino so para depois de esperar tanto quanto levou para chegar ao pico.
A razao sai do replay no fold 0 (treinado completo). Este arquivo nao importa nnunetv2: o notebook o copia como
nnunetv2/training/nnUNetTrainer/segforall_early_stop.py, onde trainer_patience.py o importa.
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path


def stop_count(ema: Sequence[float], ratio: float, min_epochs: int = 50) -> int | None:
    """Numero de epocas concluidas em que a regra manda parar (None = nao para). ema: pseudo Dice suavizado por epoca."""
    best, best_n = float("-inf"), 0
    for n, v in enumerate(ema, 1):
        if v > best:
            best, best_n = v, n
        if ratio > 0 and n >= min_epochs and n >= ratio * best_n:
            return n
    return None


def replay(ema: Sequence[float], ratios: Sequence[float] = (1.5, 2.0, 3.0), min_epochs: int = 50) -> list[dict]:
    """Aplica a regra, sem perder nada, a uma curva completa: onde pararia e quanto do melhor pseudo Dice ficaria para tras."""
    total, melhor = len(ema), max(ema)
    rows = []
    for r in ratios:
        n = stop_count(ema, r, min_epochs) or total
        rows.append(dict(razao=r, para_em=n, economiza_pct=round(100 * (total - n) / total, 1),
                         melhor_ate_ai=round(max(ema[:n]), 4), perda_vs_melhor=round(melhor - max(ema[:n]), 4)))
    return rows


def replay_from_checkpoint(path: Path, **kw) -> tuple[list[float], list[dict]]:
    import torch  # so aqui: o resto do modulo nao precisa de torch
    ema = torch.load(path, map_location="cpu", weights_only=False)["logging"]["ema_fg_dice"]
    ema = [float(x) for x in ema]
    return ema, replay(ema, **kw)


class EarlyStop(Exception):
    pass


class RelativePatience:
    """Mixin para nnUNetTrainer. Configuracao por variaveis de ambiente (o notebook as define por fold):
    SEGFORALL_EPOCHS (padrao 250), SEGFORALL_PATIENCE_RATIO (padrao 0 = desligada), SEGFORALL_MIN_EPOCHS (padrao 50).
    Com a regra ligada, so o checkpoint_best vale: o final fica com a taxa de aprendizado alta."""

    def _patience_setup(self):
        self.num_epochs = int(os.environ.get("SEGFORALL_EPOCHS", 250))
        self._ratio = float(os.environ.get("SEGFORALL_PATIENCE_RATIO", 0))
        self._min_epochs = int(os.environ.get("SEGFORALL_MIN_EPOCHS", 50))

    def on_epoch_end(self):
        super().on_epoch_end()
        ema = list(self.logger.my_fantastic_logging["ema_fg_dice"])  # restaurado do checkpoint ao retomar com --c
        n = stop_count(ema, self._ratio, self._min_epochs)
        if n is not None and n < self.num_epochs:
            best_n = max(range(len(ema)), key=ema.__getitem__) + 1
            info = dict(parou_em=n, melhor_em=best_n, razao=self._ratio, min_epochs=self._min_epochs, epocas_previstas=self.num_epochs)
            self.print_to_log_file(f"Parada antecipada: {info}")
            Path(self.output_folder, "early_stop.json").write_text(json.dumps(info, indent=2) + "\n")
            raise EarlyStop

    def run_training(self):
        try:
            super().run_training()
        except EarlyStop:
            self.on_train_end()  # no laco normal ele roda depois do ultimo epoch; aqui o laco foi interrompido
