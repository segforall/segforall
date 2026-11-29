"""Antes de qualquer treino: sorteia o teste, monta os 5 folds, grava os criterios informados e congela tudo com hash.

Uso: python -m v4_common.freeze <dataset nnU-Net> --out <pasta> --min-test-dice X [--max-cv-gap X]
     [--max-side-swap X --side-pairs 1,2 3,4] [--seed N] [--test-fraction 0.2] [--test-list ids.txt] [--patients case_patient.csv]
Nao ha valor padrao para nenhum criterio e nada ja congelado e sobrescrito. Codigo de saida: 0 ou 2.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from .split import assert_disjoint, freeze_split

N_FOLDS = 5
ARQUIVOS = ("criteria.json", "test_list.json", "splits_final.json", "freeze_info.json")
CRITERIOS = ("test_dice_min", "gap_max_dice_vs_cv", "side_swap_max")


def _dataset_json(dataset: Path) -> dict:
    return json.loads((Path(dataset) / "dataset.json").read_text(encoding="utf-8"))


def _n_canais(j: dict) -> int:
    """Arquivos por caso: imagem natural colorida e um arquivo so com R, G e B."""
    nomes = list(j["channel_names"].values())
    return 1 if j["file_ending"] in (".png", ".bmp", ".tif") and nomes == ["R", "G", "B"] else len(nomes)


def _canais(pasta: Path, cid: str, n: int, ext: str) -> list[Path]:
    arquivos = [pasta / f"{cid}_{i:04d}{ext}" for i in range(n)]
    faltam = [p.name for p in arquivos if not p.is_file()]
    if faltam:
        raise ValueError(f"canais ausentes: {faltam}")
    return arquivos


def dataset_cases(dataset: Path) -> dict[str, list[Path]]:
    """{id: arquivos dos canais}; o id vem do nome em labelsTr."""
    dataset = Path(dataset)
    j = _dataset_json(dataset)
    ext, n = j["file_ending"], _n_canais(j)
    ids = sorted(p.name[: -len(ext)] for p in (dataset / "labelsTr").glob(f"*{ext}") if not p.name.startswith("."))
    if not ids:
        raise ValueError("nenhum rotulo em labelsTr")
    casos = {cid: _canais(dataset / "imagesTr", cid, n, ext) for cid in ids}
    usados = {p for lista in casos.values() for p in lista}
    sobra = sorted(p.name for p in (dataset / "imagesTr").glob(f"*{ext}") if not p.name.startswith(".") and p not in usados)
    if sobra:
        raise ValueError(f"imagens sem rotulo: {sobra[:5]}")
    return casos


def _hash(arquivos: list[Path]) -> str:
    h = hashlib.sha256()
    for p in arquivos:  # os pixels, nao os bytes: o mesmo exame salvo duas vezes tem cabecalhos diferentes
        if p.name.lower().endswith((".png", ".tif", ".tiff", ".bmp")):
            with Image.open(p) as im:
                a = np.asarray(im)
        else:
            a = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
        h.update(f"{a.shape}{a.dtype}".encode() + a.tobytes())
    return h.hexdigest()


def _grupos(casos: dict[str, list[Path]], pacientes: dict[str, str] | None) -> tuple[list[list[str]], list[list[str]]]:
    """(grupos que nao podem ser separados, grupos de imagens identicas)."""
    pai = {c: c for c in casos}

    def raiz(c):
        while pai[c] != c:
            c = pai[c]
        return c

    iguais = defaultdict(list)
    for cid, arquivos in casos.items():
        iguais[_hash(arquivos)].append(cid)
    identicos = [ids for ids in iguais.values() if len(ids) > 1]
    juntos = list(identicos)
    if pacientes is not None:
        faltam = sorted(c for c in casos if not pacientes.get(c))
        if faltam:
            raise ValueError(f"casos sem paciente na tabela: {faltam[:5]}")
        por_paciente = defaultdict(list)
        for cid in casos:
            por_paciente[pacientes[cid]].append(cid)
        juntos += list(por_paciente.values())
    for ids in juntos:
        for outro in ids[1:]:
            pai[raiz(outro)] = raiz(ids[0])
    grupos = defaultdict(list)
    for cid in sorted(casos):
        grupos[raiz(cid)].append(cid)
    return sorted(grupos.values()), identicos


def _conferir_criterios(criterios: dict, rotulos: set[int]) -> None:
    usados = [k for k in CRITERIOS if k in criterios]
    if not usados or set(criterios) - set(CRITERIOS) - {"side_pairs"}:
        raise ValueError(f"informe ao menos um criterio entre {CRITERIOS}")
    if any(not (isinstance(criterios[k], (int, float)) and 0 <= criterios[k] <= 1) for k in usados):
        raise ValueError("cada criterio e um numero entre 0 e 1")
    pares = criterios.get("side_pairs")
    if ("side_swap_max" in criterios) != bool(pares):
        raise ValueError("side_swap_max e side_pairs andam juntos")
    if pares and any(len(p) != 2 or p[0] == p[1] or not set(p) <= rotulos for p in pares):
        raise ValueError("cada par de lados precisa de dois numeros de rotulo diferentes do dataset.json")


def freeze(dataset: Path, out: Path, criteria: dict, seed: int = 12345, fraction: float = 0.2,
           test_ids: list[str] | None = None, patients: dict[str, str] | None = None) -> dict:
    dataset, out = Path(dataset), Path(out)
    if any((out / n).exists() for n in ARQUIVOS):
        raise ValueError("ja ha arquivos congelados nessa pasta; nada foi alterado")
    casos = dataset_cases(dataset)
    ext = _dataset_json(dataset)["file_ending"]
    if "ignore" in _dataset_json(dataset)["labels"]:
        raise ValueError("rotulo 'ignore' (anotacao esparsa) nao e atendido: a avaliacao o contaria como estrutura")
    _conferir_criterios(criteria, {v for v in _dataset_json(dataset)["labels"].values() if isinstance(v, int) and v})
    grupos, identicos = _grupos(casos, patients)
    ordem = [grupos[i] for i in np.random.default_rng(seed).permutation(len(grupos))]
    if test_ids is None:
        if not 0 < fraction < 1:
            raise ValueError("a fracao de teste fica entre 0 e 1")
        teste: list[str] = []
        while ordem and len(teste) < round(fraction * len(casos)):
            teste += ordem.pop(0)
    else:
        teste = sorted(set(test_ids))
        desconhecidos = sorted(set(teste) - set(casos))
        if desconhecidos:
            raise ValueError(f"ids da lista de teste que nao existem: {desconhecidos[:5]}")
        divididos = [g for g in grupos if 0 < len(set(g) & set(teste)) < len(g)]
        if divididos:
            raise ValueError(f"a lista de teste separa imagens identicas ou casos do mesmo paciente: {divididos[:3]}")
        ordem = [g for g in ordem if not set(g) <= set(teste)]
    if not teste:
        raise ValueError("o teste ficou vazio")
    if len(ordem) < N_FOLDS:
        raise ValueError(f"sobram menos de {N_FOLDS} grupos para os folds")
    validacao: list[list[str]] = [[] for _ in range(N_FOLDS)]
    for g in ordem:
        min(validacao, key=len).extend(g)
    treino = {c for v in validacao for c in v}
    folds = [{"train": sorted(treino - set(v)), "val": sorted(v)} for v in validacao]
    assert_disjoint(teste, folds)
    info = {"seed": seed, "n_train": len(treino), "n_test": len(teste), "grupos_identicos": identicos,
            "origem_teste": "sorteio" if test_ids is None else "lista oficial",
            "independencia_paciente": "verificada pela tabela" if patients is not None else "NAO verificada"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "criteria.json").write_text(json.dumps(criteria, indent=2) + "\n", encoding="utf-8")
    conteudo = {c: _hash(arquivos + [dataset / "labelsTr" / f"{c}{ext}"]) for c, arquivos in casos.items()}
    freeze_split(teste, folds, out / "criteria.json", out / "test_list.json", conteudo)
    (out / "splits_final.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    (out / "freeze_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def separate_test(dataset: Path, frozen: dict) -> dict:
    """Move os casos de teste congelados para imagesTs/labelsTs. Pode ser repetido; falha se o dataset mudou."""
    dataset = Path(dataset)
    j = _dataset_json(dataset)
    ext, n = j["file_ending"], _n_canais(j)
    teste = set(frozen["test"])
    treino = {c for f in frozen["folds"] for c in f["train"] + f["val"]}
    onde = {s: {p.name[: -len(ext)] for p in (dataset / f"labels{s}").glob(f"*{ext}") if not p.name.startswith(".")}
            for s in ("Tr", "Ts")}
    if onde["Tr"] | onde["Ts"] != teste | treino or onde["Tr"] & onde["Ts"] or onde["Ts"] - teste:
        raise ValueError("os casos do dataset diferem do que foi congelado")
    arquivos = {c: _canais(dataset / ("imagesTr" if c in onde["Tr"] else "imagesTs"), c, n, ext) for c in teste | treino}
    for cid, esperado in frozen.get("casos", {}).items():
        rotulo = dataset / ("labelsTr" if cid in onde["Tr"] else "labelsTs") / f"{cid}{ext}"
        if _hash(arquivos[cid] + [rotulo]) != esperado:
            raise ValueError(f"o conteudo do caso {cid} mudou desde o congelamento")
    for pasta in ("imagesTs", "labelsTs"):
        (dataset / pasta).mkdir(exist_ok=True)
    for cid in sorted(teste & onde["Tr"]):
        for p in arquivos[cid]:
            p.rename(dataset / "imagesTs" / p.name)
        (dataset / "labelsTr" / f"{cid}{ext}").rename(dataset / "labelsTs" / f"{cid}{ext}")
    j["numTraining"] = len(treino)
    (dataset / "dataset.json").write_text(json.dumps(j, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"treino": len(treino), "teste": len(teste)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-test-dice", type=float)
    ap.add_argument("--max-cv-gap", type=float)
    ap.add_argument("--max-side-swap", type=float)
    ap.add_argument("--side-pairs", nargs="+")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--test-list")
    ap.add_argument("--patients")
    a = ap.parse_args(argv)
    try:
        crit = {k: v for k, v in zip(CRITERIOS, (a.min_test_dice, a.max_cv_gap, a.max_side_swap)) if v is not None}
        if a.side_pairs:
            crit["side_pairs"] = [[int(v) for v in p.split(",")] for p in a.side_pairs]
        ids = pacientes = None
        if a.test_list:
            ids = [l.strip() for l in Path(a.test_list).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        if a.patients:
            with open(a.patients, encoding="utf-8-sig", newline="") as f:
                pacientes = {r["case"].strip(): r["patient"].strip() for r in csv.DictReader(f)}
        info = freeze(Path(a.dataset), Path(a.out), crit, a.seed, a.test_fraction, ids, pacientes)
    except (OSError, ValueError, KeyError, AttributeError, RuntimeError) as e:
        print(f"nada foi congelado: {e!r}" if isinstance(e, KeyError) else f"nada foi congelado: {e}")
        return 2
    print(f"treino {info['n_train']} | teste {info['n_test']} | independencia entre pacientes: {info['independencia_paciente']}")
    if info["grupos_identicos"]:
        print(f"[AVISO] {len(info['grupos_identicos'])} grupo(s) de imagens identicas mantidos juntos; veja freeze_info.json")
    print("Faca o commit desses arquivos antes do primeiro treino.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
