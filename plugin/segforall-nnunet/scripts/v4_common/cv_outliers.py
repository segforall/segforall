"""Casos com resultado muito abaixo do resto na validacao cruzada, cruzados com os candidatos do inspetor (fase 6/2 da skill).

Uso: python -m v4_common.cv_outliers cv_por_caso.csv [--metric dice] [--inspector relatorio.json]
O CSV tem a coluna `caso` e a metrica; se tiver `estrutura`, a mediana e por estrutura. Casos com ids como NasalSeg_0095 e P095
casam pelo numero final. Nao decide quem errou, modelo ou anotacao: so mostra onde os dois sinais concordam, para um especialista olhar.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

MIN_DROP = 0.1  # queda minima abaixo da mediana; evita marcar folga numerica quando a MAD e minuscula
K_MAD = 5.0
CODES = ("volume_atipico", "lado_trocado", "alinhamento_suspeito")


def _num(case_id: str) -> str:
    m = re.search(r"(\d+)$", case_id)
    return str(int(m.group(1))) if m else case_id


def cv_outliers(rows: list[dict], metric: str = "dice", min_drop: float = MIN_DROP, absolute: bool = False,
                useless: list[str] | None = None) -> dict[str, list[str]]:
    """{numero do caso: [estruturas (ou 'caso') em que ficou muito abaixo]}. absolute=True trata |valor| maior como pior (erro de contagem).
    `useless` recebe os grupos em que a metrica e tao dispersa que o limite cai abaixo de zero (nada pode ser marcado: nao diz que esta tudo bem).
    shortcut: so olha queda; sem estrutura agrupa tudo junto."""
    groups = defaultdict(list)
    for r in rows:
        v = float(r[metric])
        groups[r.get("estrutura", "caso")].append((r["caso"], -abs(v) if absolute else v))
    out = defaultdict(list)
    for name, vals in groups.items():
        v = [x for _, x in vals]
        med = statistics.median(v)
        mad = 1.4826 * statistics.median(abs(x - med) for x in v)
        limit = med - max(K_MAD * mad, min_drop)
        if limit <= 0 < max(v) and not absolute and useless is not None:
            useless.append(name)
        for case, x in vals:
            if x < limit:
                out[_num(case)].append(name)
    return dict(out)


def cross(cv: dict[str, list[str]], inspector: dict, in_cv: set[str] | None = None) -> list[dict]:
    rows, seen = [], set()
    for f in inspector["findings"]:
        if f["code"] in CODES:
            for cid in f["ids"]:
                seen.add(_num(cid))
                hit = cv.get(_num(cid))
                absent = in_cv is not None and _num(cid) not in in_cv  # ex.: duplicata removida do treino nao tem resultado de CV
                rows.append({"caso": cid, "inspetor": f["code"], "cv": ", ".join(hit) if hit else None,
                             "veredito": "sinal nos dois" if hit else "fora da CV" if absent else "sem sinal na CV"})
    rows += [{"caso": n, "inspetor": None, "cv": ", ".join(s), "veredito": "so na CV"} for n, s in sorted(cv.items()) if n not in seen]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--metric", default="dice")
    ap.add_argument("--inspector")
    ap.add_argument("--abs", action="store_true", help="maior |valor| e pior (erro de contagem com sinal)")
    ap.add_argument("--min-drop", type=float, default=MIN_DROP, help="queda minima abaixo da mediana, na unidade da metrica (contagem: ex. 3)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv)))
    useless: list[str] = []
    cv = cv_outliers(rows, a.metric, a.min_drop, a.abs, useless)
    if useless:
        print(f"[AVISO] metrica {a.metric} muito dispersa em {', '.join(useless)}: o limite cai abaixo de zero e nenhum caso pode ser marcado; 'nenhum outlier' aqui nao significa que esta tudo bem", file=sys.stderr)
    if a.inspector:
        for r in cross(cv, json.loads(Path(a.inspector).read_text()), {_num(r["caso"]) for r in rows}):
            print(f"{r['veredito']:16s} {str(r['caso']):16s} inspetor={r['inspetor']} cv={r['cv']}")
    else:
        for n, s in sorted(cv.items(), key=lambda t: int(t[0]) if t[0].isdigit() else 0):
            print(f"{n}: {', '.join(s)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
