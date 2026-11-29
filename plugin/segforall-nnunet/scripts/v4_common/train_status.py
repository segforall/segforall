"""Visao do treino inteiro (5 folds) a partir de uma copia local dos logs: so le, nunca mexe.

Uso: python -m v4_common.train_status <pasta_do_trainer> [--epochs 250] [--records <pasta_de_registros>]
Codigo de saida: 0 normal, 1 erro num fold ou passo registrado como falha, 2 pasta invalida.
Pelo log nao da para saber se um treino ainda esta em andamento: o comando mostra so a idade da ultima linha.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from .calibrar_early_stop import ema_from_logs
from .diagnose_log import diagnose

N_FOLDS = 5  # shortcut: so o formato de 5 folds; treino com fold "all" nao e coberto
HORA = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", re.M)


def fold_status(fold_dir: Path, planned: int) -> dict:
    fold_dir = Path(fold_dir)
    out = {"state": "nao_iniciado", "epochs": 0, "hours_left": None, "last": None, "findings": []}
    final = (fold_dir / "checkpoint_final.pth").exists()
    logs = sorted(fold_dir.glob("training_log_*.txt"))
    if not logs:
        return {**out, "state": "concluido"} if final else out
    try:
        text = "\n".join(f.read_text(encoding="utf-8") for f in logs)
        done = len(ema_from_logs(fold_dir))
        findings = diagnose(fold_dir, planned)
    except (OSError, UnicodeDecodeError):
        return {**out, "state": "ilegivel"}
    horas = HORA.findall(text)
    if horas:  # shortcut: os logs vem da maquina do Colab, que usa UTC; em outra maquina a idade sai deslocada
        out["last"] = datetime.fromisoformat(max(horas)).replace(tzinfo=timezone.utc)
    tempos = [float(x) for x in re.findall(r"Epoch time: ([\d.]+) s", text)]
    parou_cedo = "Parada antecipada" in text  # retomar um fold assim treina mais uma epoca e reescreve o checkpoint final
    completo = done >= planned or parou_cedo
    if tempos and not completo and not final:
        out["hours_left"] = (planned - done) * statistics.median(tempos) / 3600
    out["state"] = "concluido" if final else "sem_checkpoint_final" if completo else "incompleto"
    out["epochs"] = done
    out["findings"] = [f for f in findings if f["code"] not in ("incompleto", "ritmo", "sem_log")]
    return out


def last_steps(records: Path) -> list[dict]:
    """Ultima linha (por ts) de cada passo dos registro_*.jsonl."""
    ultima: dict[str, dict] = {}
    for f in sorted(Path(records).glob("registro_*.jsonl")):
        for linha in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(linha)
                passo, ts = str(r["step"]), str(r["ts"])
            except (ValueError, KeyError, TypeError):  # linha cortada pela queda da sessao
                continue
            if passo not in ultima or ts >= str(ultima[passo]["ts"]):
                ultima[passo] = r
    return list(ultima.values())


def failed_steps(records: Path) -> list[dict]:
    return [r for r in last_steps(records) if r.get("status") == "failed"]


def next_step(folds: list[dict], pendentes: list[str] = []) -> str:
    """pendentes: passos cuja ultima linha e failed ou start (sem fim registrado)."""
    for i, f in enumerate(folds):
        if any(x["level"] == "erro" for x in f["findings"]):
            return f"fold {i}: há erro no log (acima); não retome esse fold nem avance antes de resolver."
    textos = (
        ("ilegivel", "fold {}: o log nao pode ser lido; copie os logs de novo."),
        ("incompleto", "fold {}: confirme que nenhuma sessão está treinando esse fold (duas no mesmo fold o corrompem) e retome com --c; nunca reinicie."),
    )
    for estado, texto in textos:
        for i, f in enumerate(folds):
            if f["state"] == estado:
                return texto.format(i)
    if pendentes:
        return (f"resolva antes de avançar: {', '.join(pendentes)} sem sucesso registrado. Veja o log do passo e, "
                "confirmando que nenhuma sessão o está rodando, rode-o de novo.")
    sem_final = [str(i) for i, f in enumerate(folds) if f["state"] == "sem_checkpoint_final"]
    if sem_final:
        return (f"fold(s) {', '.join(sem_final)}: confira na pasta do Drive se existe checkpoint_final.pth. Se existir, o fold "
                "terminou: não o retome. Se não existir, confirme que nenhuma sessão está nele e retome com --c.")
    for i, f in enumerate(folds):
        if f["state"] == "nao_iniciado":
            return f"fold {i}: confirme que nenhuma sessão está treinando esse fold e inicie-o."
    return "os 5 folds terminaram: rode nnUNetv2_find_best_configuration."


def main(argv=None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trainer_dir")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--records")
    a = ap.parse_args(argv)
    base = Path(a.trainer_dir)
    if not any((base / f"fold_{i}").is_dir() for i in range(N_FOLDS)):
        print("pasta invalida: nao ha fold_0 a fold_4 nela")
        return 2
    if a.records and not Path(a.records).is_dir():
        print("--records nao e uma pasta")
        return 2
    now = now or datetime.now(timezone.utc)
    folds = [fold_status(base / f"fold_{i}", a.epochs) for i in range(N_FOLDS)]
    erro, pendentes = False, []
    for i, f in enumerate(folds):
        resta = f"faltam {f['hours_left']:.1f} h" if f["hours_left"] is not None else "-"
        idade = f"última linha há {max(0, int((now - f['last']).total_seconds() // 3600))} h" if f["last"] else "-"
        print(f"fold {i} | {f['state']} | {f['epochs']}/{a.epochs} | {resta} | {idade}")
        for x in f["findings"]:
            print(f"    [{x['level'].upper()}] {x['code']}: {x['msg']}")
        erro |= f["state"] == "ilegivel" or any(x["level"] == "erro" for x in f["findings"])
    if a.records:
        try:
            passos = last_steps(Path(a.records))
        except OSError:
            print("registros ilegiveis")
            return 2
        for r in passos:
            marca = {"failed": "[FALHA]", "start": "[SEM FIM]"}.get(r.get("status"))
            if marca:
                print(f"{marca} passo {r['step']} em {r['ts']}")
                pendentes.append(str(r["step"]))
                erro |= marca == "[FALHA]"
    print(f"Próximo passo: {next_step(folds, pendentes)}")
    return 1 if erro else 0


if __name__ == "__main__":
    sys.exit(main())
