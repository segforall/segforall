import json
from types import SimpleNamespace

import numpy as np
import pytest

from v4_common.early_stop import EarlyStop, RelativePatience, replay, stop_count


def curve(peak=68, total=250, top=0.95):
    """Sobe ate o pico e cai devagar: o caso do NasalSeg (pico na 68 de 250)."""
    x = np.arange(1, total + 1)
    return list(np.where(x <= peak, top * (1 - np.exp(-x / 15)), top * (1 - np.exp(-peak / 15)) - 0.0005 * (x - peak)))


def test_stop_count_waits_ratio_times_the_peak_epoch():
    c = curve()
    assert stop_count(c, 2.0) == 136 and stop_count(c, 1.5) == 102 and stop_count(c, 3.0) == 204


def test_ratio_zero_never_stops_and_min_epochs_holds():
    c = curve(peak=10)
    assert stop_count(c, 0) is None
    assert stop_count(c, 2.0, min_epochs=50) == 50  # 2x10 = 20, mas o minimo manda


def test_a_late_new_best_postpones_the_stop():
    c = curve(peak=68)
    c[119] = max(c) + 0.01  # novo melhor na epoca 120: a espera passa a 240
    assert stop_count(c, 2.0) == 240


def test_monotonic_curve_never_stops():
    assert stop_count(list(np.linspace(0.1, 0.9, 250)), 2.0) is None


def test_replay_reports_saving_and_loss():
    c = curve()
    rows = {r["razao"]: r for r in replay(c)}
    assert rows[2.0]["para_em"] == 136 and rows[2.0]["economiza_pct"] == 45.6 and rows[2.0]["perda_vs_melhor"] == 0.0
    late = curve()
    late[200:] = [max(late) + 0.02] * 50  # ganho tardio: a razao 1.5 perderia
    assert {r["razao"]: r for r in replay(late)}[1.5]["perda_vs_melhor"] == pytest.approx(0.02, abs=1e-4)


class _BaseTrainer:
    """Mesmo contrato que o nnUNetTrainer usa: on_epoch_end incrementa a epoca; run_training faz o laco e termina com on_train_end."""

    def __init__(self, series, out):
        self.num_epochs, self.current_epoch, self.ended = 250, 0, 0
        self.logger = SimpleNamespace(my_fantastic_logging={"ema_fg_dice": []})
        self._series, self.output_folder, self.log = series, out, []

    def print_to_log_file(self, msg):
        self.log.append(msg)

    def on_epoch_end(self):
        self.logger.my_fantastic_logging["ema_fg_dice"].append(self._series[self.current_epoch])
        self.current_epoch += 1

    def on_train_end(self):
        self.ended += 1

    def run_training(self):
        for _ in range(self.current_epoch, self.num_epochs):
            self.on_epoch_end()
        self.on_train_end()


class _T(RelativePatience, _BaseTrainer):
    def __init__(self, series, out):
        super().__init__(series, out)
        self._patience_setup()


def test_mixin_stops_where_replay_says_and_writes_marker(tmp_path, monkeypatch):
    c = curve()
    monkeypatch.setenv("SEGFORALL_PATIENCE_RATIO", "2")
    t = _T(c, tmp_path)
    t.run_training()
    assert t.current_epoch == 136 == stop_count(c, 2.0) and t.ended == 1
    info = json.loads((tmp_path / "early_stop.json").read_text())
    assert info["parou_em"] == 136 and info["melhor_em"] == 68 and any("Parada antecipada" in m for m in t.log)


def test_mixin_off_by_default_runs_all_epochs_and_epochs_from_env(tmp_path, monkeypatch):
    t = _T(curve(), tmp_path)
    t.run_training()
    assert t.current_epoch == 250 and t.ended == 1 and not (tmp_path / "early_stop.json").exists()
    monkeypatch.setenv("SEGFORALL_EPOCHS", "100")
    t = _T(curve(total=100), tmp_path)
    t.run_training()
    assert t.current_epoch == 100


def test_mixin_resumes_from_restored_logger_with_the_same_decision(tmp_path, monkeypatch):
    c = curve()
    monkeypatch.setenv("SEGFORALL_PATIENCE_RATIO", "2")
    t = _T(c, tmp_path)
    t.logger.my_fantastic_logging["ema_fg_dice"] = list(c[:100])  # sessao caiu na epoca 100; --c restaura o logger
    t.current_epoch = 100
    t.run_training()
    assert t.current_epoch == 136


def test_stop_does_not_trigger_when_it_would_coincide_with_the_last_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGFORALL_PATIENCE_RATIO", "3")
    t = _T(curve(peak=83), tmp_path)  # 3x83 = 249 < 250: para; com pico 84, 252 > 250: nao para
    t.run_training()
    assert t.current_epoch == 249
    t = _T(curve(peak=84), tmp_path)
    t.run_training()
    assert t.current_epoch == 250 and t.ended == 1
