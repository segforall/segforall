"""Pagina local para um especialista revisar anotacoes suspeitas e registrar o veredito. Nao altera imagens nem mascaras.

Uso: python -m v4_common.review_cases imagens/ mascaras/ --out pasta_nova [--inspector relatorio.json] [--cv cv_por_caso.csv]
As imagens geradas sao dados de paciente: quem as abre e o especialista, nunca um agente de IA, e nao devem ser enviadas.
Codigo de saida: 0 pagina gravada (ou nenhum suspeito), 1 algum caso nao pode ser desenhado, 2 argumentos ou pastas invalidos.
"""
from __future__ import annotations

import argparse
import colorsys
import csv
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .cv_outliers import CODES, MIN_DROP, _num, cv_outliers
from .inspect_dataset import EXTS_2D, _index, _read

LADO = 512
CORES = ((255, 48, 48), (48, 220, 48), (64, 128, 255), (255, 220, 0), (255, 64, 255), (0, 230, 230), (255, 140, 0), (160, 96, 255))
MOTIVOS = {"volume_atipico": "volume de rótulo atípico", "lado_trocado": "rótulo lateral do lado oposto",
           "alinhamento_suspeito": "alinhamento imagem/máscara suspeito"}
AVISO = ("As imagens seguem a ordem dos dados armazenados, não a convenção radiológica: confirme direita e esquerda num "
         "visualizador. Poucos cortes não mostram o volume todo. Contém dados de paciente: não envie.")


def cores(rotulos: list[int]) -> dict[int, tuple[int, int, int]]:
    """Uma cor diferente por rotulo do caso. shortcut: com dezenas de rotulos os tons ficam proximos; confira num visualizador."""
    if len(rotulos) <= len(CORES):
        return dict(zip(rotulos, CORES))
    n = len(rotulos)
    return {v: tuple(round(255 * c) for c in colorsys.hsv_to_rgb(i / n, 1.0, 1.0 if i % 2 else 0.75)) for i, v in enumerate(rotulos)}


def _rotulos(m: np.ndarray) -> list[int]:
    return [int(v) for v in np.unique(m.astype(np.int32)) if v != 0]


def collect_cases(ids: list[str], inspector: dict | None, cv: dict | None) -> dict[str, dict]:
    """{id do caso: {"motivos": [...], "rotulos": rotulos apontados por volume_atipico}}."""
    out: dict[str, dict] = {}

    def caso(cid):
        return out.setdefault(cid, {"motivos": [], "rotulos": []})

    for f in (inspector or {}).get("findings", []):
        if f["code"] in CODES:
            for cid in f["ids"]:
                c = caso(cid)
                rotulo = f.get("label")
                c["motivos"].append(MOTIVOS[f["code"]] + (f" (rótulo {rotulo})" if rotulo is not None else ""))
                if rotulo is not None and rotulo not in c["rotulos"]:
                    c["rotulos"].append(rotulo)
    for numero, estruturas in (cv or {}).items():
        for cid in [i for i in sorted(set(ids) | set(out)) if _num(i) == numero] or [numero]:
            caso(cid)["motivos"].append(f"validação cruzada: muito abaixo em {', '.join(estruturas)}")
    return out


def _imagem(path: Path):
    """(array float, espacamento (x, y, z) ou None). Em 2D nao usa o leitor do inspetor, que corta PNG de 16 bits."""
    if path.suffix.lower() in EXTS_2D:
        with Image.open(path) as im:
            a = np.array(im.convert("RGB") if im.mode in ("P", "CMYK") else im, dtype=np.float32)
        return (a[..., :3].mean(axis=2) if a.ndim == 3 else a), None
    a, _, head, _ = _read(path)
    return a.astype(np.float32), head["spacing"]


def _contorno(cinza: np.ndarray, m: np.ndarray, tamanho: tuple[int, int], paleta: dict) -> tuple[Image.Image, Image.Image]:
    """(corte limpo, corte com contornos), no tamanho (largura, altura)."""
    base = np.array(Image.fromarray(cinza).resize(tamanho, Image.BILINEAR).convert("RGB"))
    m = m.astype(np.int32)
    reduzida = np.zeros(base.shape[:2], np.int32)
    # um rotulo por vez, com BOX e > 0: ao encolher, linha fina ou ponto nao some; os menores sao desenhados por ultimo
    for v in sorted(_rotulos(m), key=lambda v: -int((m == v).sum())):
        presenca = Image.fromarray((m == v).astype(np.float32)).resize(tamanho, Image.BOX)
        reduzida[np.array(presenca) > 0] = v
    p = np.pad(reduzida, 1)
    borda = (reduzida != 0) & ((reduzida != p[:-2, 1:-1]) | (reduzida != p[2:, 1:-1])
                               | (reduzida != p[1:-1, :-2]) | (reduzida != p[1:-1, 2:]))
    marcada = base.copy()
    for v in np.unique(reduzida[borda]):
        marcada[borda & (reduzida == v)] = paleta[int(v)]
    return Image.fromarray(base), Image.fromarray(marcada)


def _colar(linhas: list[list[Image.Image]], folga: int = 6) -> Image.Image:
    largura = max(sum(i.width + folga for i in l) for l in linhas) - folga
    altura = sum(max(i.height for i in l) + folga for l in linhas) - folga
    out, y = Image.new("RGB", (largura, altura), (40, 40, 40)), 0
    for l in linhas:
        x = 0
        for i in l:
            out.paste(i, (x, y))
            x += i.width + folga
        y += max(i.height for i in l) + folga
    return out


def render(img_path: Path, mask_path: Path, labels: list[int]) -> Image.Image:
    """2D: limpa e com contorno lado a lado. 3D: tres planos (limpos em cima, com contornos embaixo) por rotulo apontado."""
    a, esp = _imagem(Path(img_path))
    m = _read(Path(mask_path))[0]
    if a.shape != m.shape:
        raise ValueError("tamanhos diferentes")
    if a.ndim not in (2, 3):
        raise ValueError("formato não suportado")
    a = np.nan_to_num(a)
    lo, hi = np.percentile(a, (1, 99))
    cinza = (np.clip((a - lo) / ((hi - lo) or 1), 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        escala = min(1.0, LADO * 2 / max(a.shape))
        tamanho = (max(1, round(a.shape[1] * escala)), max(1, round(a.shape[0] * escala)))
        return _colar([list(_contorno(cinza, m, tamanho, cores(_rotulos(m))))])
    paleta = cores(_rotulos(m))
    alvos = [m == v for v in labels if (m == v).any()] or [m != 0]
    mm = np.array(esp[::-1])  # ordem do array: z, y, x
    escala = LADO / max(np.array(a.shape) * mm)  # mesma escala nos tres planos
    linhas = []
    for alvo in alvos:
        centro = np.argwhere(alvo).mean(axis=0) if alvo.any() else (np.array(a.shape) - 1) / 2
        limpas, marcadas = [], []
        for eixo in range(3):
            corte = int(round(centro[eixo]))
            linha, coluna = [e for e in range(3) if e != eixo]
            tamanho = (max(1, round(a.shape[coluna] * mm[coluna] * escala)), max(1, round(a.shape[linha] * mm[linha] * escala)))
            limpa, marcada = _contorno(cinza.take(corte, axis=eixo), m.take(corte, axis=eixo), tamanho, paleta)
            limpas.append(limpa)
            marcadas.append(marcada)
        linhas += [limpas, marcadas]
    return _colar(linhas)


def _celula(texto: str) -> str:
    """Impede a planilha de executar um texto como formula."""
    return "'" + texto if texto[:1] in ("=", "+", "-", "@", "\t", "\r") else texto


def _pagina(blocos: list[str]) -> str:
    return ('<!doctype html><meta charset="utf-8"><title>Revisão de anotações</title>'
            "<style>body{font-family:sans-serif;margin:2em}img{max-width:100%}section{border-top:1px solid #ccc}</style>"
            f"<h1>Revisão de anotações</h1><p><strong>{AVISO}</strong></p><p>Registre o veredito (erro, correto, dúvida) em "
            "vereditos.csv.</p>" + "".join(blocos))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inspector")
    ap.add_argument("--cv")
    ap.add_argument("--metric", default="dice")
    ap.add_argument("--abs", action="store_true")
    ap.add_argument("--min-drop", type=float, default=MIN_DROP)
    ap.add_argument("--image-suffix", default="_0000")
    ap.add_argument("--label-suffix", default="")
    a = ap.parse_args(argv)
    images, labels, out = Path(a.images), Path(a.labels), Path(a.out).resolve()
    if not (a.inspector or a.cv):
        print("informe --inspector ou --cv")
        return 2
    if not (images.is_dir() and labels.is_dir()):
        print("pasta de imagens ou de mascaras invalida")
        return 2
    # samefile e nao comparacao de texto: o disco do macOS ignora maiusculas
    if any(p.exists() and (p.samefile(images) or p.samefile(labels)) for p in (out, *out.parents)):
        print("--out nao pode ficar dentro do dataset")
        return 2
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print("--out ja existe e nao esta vazia: use uma pasta nova, para nao sobrescrever vereditos")
        return 2
    try:
        rel = json.loads(Path(a.inspector).read_text(encoding="utf-8")) if a.inspector else None
        cv = None
        if a.cv:
            with open(a.cv, encoding="utf-8-sig", newline="") as f:
                cv = cv_outliers(list(csv.DictReader(f)), a.metric, a.min_drop, a.abs)
        imgs, labs = _index(images, a.image_suffix), _index(labels, a.label_suffix)
        if rel is not None and not (isinstance(rel, dict) and isinstance(rel.get("findings"), list)):
            print("--inspector nao e um relatorio do inspetor")
            return 2
        casos = collect_cases(sorted(set(imgs) | set(labs)), rel, cv)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"relatorio, CSV ou pasta ilegivel ({type(e).__name__})")
        return 2
    if not casos:
        print("nenhum caso suspeito; nada foi gravado")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    blocos, linhas, falhas = [], [], 0
    for n, cid in enumerate(sorted(casos), 1):
        c = casos[cid]
        motivos = "; ".join(c["motivos"])
        corpo = f"<section><h2>{html.escape(cid)}</h2><p>{html.escape(motivos)}</p>"
        try:
            if cid not in imgs or cid not in labs:
                raise FileNotFoundError
            figura = render(imgs[cid], labs[cid], c["rotulos"])
            nome = f"caso_{n:03d}.png"  # nunca o id, que pode identificar o paciente
            figura.save(out / nome)
            paleta = cores(_rotulos(_read(labs[cid])[0]))
            legenda = " ".join(f'<span style="color:rgb{c}">&#9632; {v}</span>' for v, c in paleta.items())
            corpo += f'<p>rótulos: {legenda or "nenhum"}</p><img src="{nome}" alt="caso {n}">'
        except Exception as e:  # um caso ruim fica na lista, nunca derruba os outros
            falhas += 1
            razao = "arquivo ausente" if isinstance(e, FileNotFoundError) else str(e) if str(e) == "tamanhos diferentes" else "arquivo ilegível"
            corpo += f"<p><strong>não desenhado: {razao}</strong></p>"
        blocos.append(corpo + "</section>")
        linhas.append({"caso": _celula(cid), "motivos": _celula(motivos), "veredito": "", "observacao": "", "revisor": ""})
    with open(out / "vereditos.csv", "x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    (out / "index.html").write_text(_pagina(blocos), encoding="utf-8")
    print(f"{len(casos)} casos para revisar, {falhas} nao desenhados. Pasta: {out}")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
