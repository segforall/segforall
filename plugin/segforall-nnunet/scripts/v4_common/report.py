"""Rascunho de relatorio para artigo a partir dos arquivos de uma execucao do notebook generico. So le essas entradas.

Uso: python -m v4_common.report --frozen <pasta> --evaluation <pasta> --dataset-json <arquivo> --lang en|pt --out <pasta nova>
     [--config 3d_fullres] [--epochs 250] [--trainer nome] [--nnunet-version v] [--early-stop razao]
     [--predicted teste_previsto.json] [--verdicts vereditos.csv]
Antes de gravar confere o congelamento, os casos da validacao cruzada e do teste, as medias e o veredito; qualquer divergencia
nao grava nada (codigo 2).
O texto nao cita nenhum id de caso. O que nao esta nos arquivos sai como [A PREENCHER].
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluate import summarize, verdict
from .split import verify_frozen

# veredito escrito pelo especialista -> chave; texto livre vira "outro" para nao levar um id de caso ao relatorio
VEREDITOS = {"erro": "erro", "error": "erro", "correto": "correto", "correct": "correto", "dúvida": "duvida", "duvida": "duvida",
             "unsure": "duvida", "": "vazio"}

T = {
    "pt": {
        "falta": "[A PREENCHER]", "nc": "não calculável", "sim": "atendido", "nao": "NÃO ATENDIDO",
        "titulo": "Rascunho de relatório", "intro": "Introdução", "disc": "Discussão", "concl": "Conclusões",
        "metodos": "Métodos", "dados": "Dados", "modalidade": "Modalidade (canais)", "rotulos": "Rótulos",
        "ntreino": "Casos de treino", "nteste": "Casos de teste", "divisao": "Divisão",
        "divisao_txt": "Teste congelado antes do treino, com hash; {folds} folds de validação cruzada só com os casos de treino, sorteados com a semente {seed}; grupos de imagens idênticas mantidos juntos: {iguais} (contagem registrada em freeze_info.json, fora do hash).",
        "origem": "Conjunto de teste", "sorteio": "sorteado com a mesma semente", "lista oficial": "lista oficial fornecida",
        "indep": "Independência entre pacientes", "verificada": "registrada como verificada pela tabela caso-paciente (freeze_info.json, fora do hash)", "nao_verificada": "NÃO VERIFICADA",
        "treino": "Treino", "config": "Configuração da rede", "trainer": "Trainer", "epocas": "Número máximo de épocas", "versao": "Versão do nnU-Net",
        "parada": "Razão da parada antecipada", "checkpoint": "Checkpoint", "data": "Data da previsão do teste",
        "otimista": "O checkpoint best é escolhido pelo pseudo Dice nos próprios casos de validação de cada fold: a estimativa da validação cruzada é otimista.",
        "aval": "Avaliação",
        "aval_txt": "Dice e HD95 por caso e por rótulo (HD95 em {unidade}). Dice geral: média, por caso, dos rótulos presentes na referência ou na previsão, e depois média entre os casos; rótulo ausente em ambas fica fora. A média do HD95 exclui os casos em que a estrutura falta na previsão ou na referência, contados na coluna sem HD95: uma estrutura não detectada não piora o HD95. Intervalo de 95% por bootstrap sobre os casos. O pós-processamento foi escolhido só na validação cruzada e aplicado à validação cruzada e ao teste, como no notebook de treino genérico. O teste foi previsto uma única vez, com o conjunto dos modelos dos cinco folds.",
        "pixels": "pixels", "fisica": "unidade do espaçamento da imagem, em geral milímetros",
        "resultados": "Resultados", "geral": "Dice médio geral", "cv": "Validação cruzada", "teste": "Teste", "casos": "casos",
        "sem_rotulo": "casos sem nenhum rótulo", "ic": "IC95", "rotulo": "Rótulo", "ausente": "ausente na referência e na previsão",
        "sem_hd": "sem HD95", "fonte": "Fonte",
        "criterios": "Critérios definidos antes do treino e veredito", "criterio": "Critério", "limite": "Limite",
        "observado": "Observado", "situacao": "Situação", "global": "Veredito",
        "c_test_dice_min": "Dice mínimo no teste", "c_gap_max_dice_vs_cv": "Queda máxima do Dice no teste em relação à validação cruzada",
        "c_side_swap_max": "Fração máxima de voxels no lado oposto",
        "piores": "Cinco piores casos de teste (Dice médio por caso, sem identificação)", "posicao": "Posição",
        "revisao": "Revisão das anotações", "erro": "erro", "correto": "correto", "duvida": "dúvida", "vazio": "sem veredito",
        "outro": "outro", "limitacoes": "Limitações",
        "lim": ["Um único dataset.", "Teste com {n} casos.", "Sem validação externa.", "Não validado para uso clínico."],
        "lim_indep": "A independência entre pacientes não foi verificada.",
        "lim_indep_reg": "A verificação da independência entre pacientes consta de um arquivo fora do hash.",
        "ia": "Uso de inteligência artificial",
        "ia_txt": "As tabelas e o texto padronizado deste rascunho foram gerados por um comando do plugin SegForAll, usado com um assistente de IA, a partir dos arquivos da execução. Conferido pelos autores:",
    },
    "en": {
        "falta": "[TO FILL]", "nc": "not computable", "sim": "met", "nao": "NOT MET",
        "titulo": "Report draft", "intro": "Introduction", "disc": "Discussion", "concl": "Conclusions",
        "metodos": "Methods", "dados": "Data", "modalidade": "Modality (channels)", "rotulos": "Labels",
        "ntreino": "Training cases", "nteste": "Test cases", "divisao": "Split",
        "divisao_txt": "Test set frozen with a hash before training; {folds} cross-validation folds from the training cases only, drawn with seed {seed}; groups of identical images kept together: {iguais} (count recorded in freeze_info.json, outside the hash).",
        "origem": "Test set", "sorteio": "drawn at random with the same seed", "lista oficial": "official list provided",
        "indep": "Patient independence", "verificada": "recorded as verified with the case-patient table (freeze_info.json, outside the hash)", "nao_verificada": "NOT VERIFIED",
        "treino": "Training", "config": "Network configuration", "trainer": "Trainer", "epocas": "Maximum epochs", "versao": "nnU-Net version",
        "parada": "Early stopping ratio", "checkpoint": "Checkpoint", "data": "Date of the test prediction",
        "otimista": "The best checkpoint is chosen by pseudo Dice on each fold's own validation cases: the cross-validation estimate is optimistic.",
        "aval": "Evaluation",
        "aval_txt": "Dice and HD95 per case and per label (HD95 in {unidade}). Overall Dice: for each case, the mean over labels present in the reference or the prediction, then the mean over cases; a label absent from both is left out. The HD95 mean excludes cases where the structure is missing from the prediction or the reference, counted in the no HD95 column: a missed structure does not worsen HD95. 95% bootstrap interval over cases. Post-processing was chosen on cross-validation only and applied to cross-validation and test, as in the generic training notebook. The test set was predicted once, with the ensemble of the five fold models.",
        "pixels": "pixels", "fisica": "the unit of the image spacing, usually millimetres",
        "resultados": "Results", "geral": "Overall mean Dice", "cv": "Cross-validation", "teste": "Test", "casos": "cases",
        "sem_rotulo": "cases with no label", "ic": "95% CI", "rotulo": "Label", "ausente": "absent from reference and prediction",
        "sem_hd": "no HD95", "fonte": "Source",
        "criterios": "Criteria set before training and verdict", "criterio": "Criterion", "limite": "Threshold",
        "observado": "Observed", "situacao": "Status", "global": "Verdict",
        "c_test_dice_min": "Minimum test Dice", "c_gap_max_dice_vs_cv": "Maximum drop of test Dice below cross-validation",
        "c_side_swap_max": "Maximum fraction of voxels on the opposite side",
        "piores": "Five worst test cases (mean Dice per case, not identified)", "posicao": "Rank",
        "revisao": "Annotation review", "erro": "error", "correto": "correct", "duvida": "unsure", "vazio": "no verdict",
        "outro": "other", "limitacoes": "Limitations",
        "lim": ["A single dataset.", "Test set of {n} cases.", "No external validation.", "Not validated for clinical use."],
        "lim_indep": "Patient independence was not verified.",
        "lim_indep_reg": "The patient-independence check is recorded in a file outside the hash.",
        "ia": "Use of artificial intelligence",
        "ia_txt": "The tables and standard text of this draft were generated by a SegForAll plugin command, used with an AI assistant, from the files of the run. Checked by the authors:",
    },
}


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _igual(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, abs_tol=1e-9)


def _linhas(path: Path, ids: list[str], rotulos: dict[str, int]) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [{"caso": r["caso"], "rotulo": r["rotulo"], "numero": int(r["numero"]), "dice": float(r["dice"]),
                 "hd95": float(r["hd95"]), "voxels_ref": int(r["voxels_ref"]), "trocados": ast.literal_eval(r["trocados"])}
                for r in csv.DictReader(f)]
    achado = Counter((r["caso"], r["rotulo"], r["numero"]) for r in rows)
    if achado != Counter((c, n, v) for c in ids for n, v in rotulos.items()):
        raise ValueError(f"{path.name} nao cobre exatamente os casos congelados, um por rotulo")
    return rows


def _conferir(congelado: Path, avaliacao: Path, dataset_json: Path) -> dict:
    verify_frozen(congelado / "test_list.json", congelado / "criteria.json")
    d = {"frozen": _json(congelado / "test_list.json"), "crit": _json(congelado / "criteria.json"),
         "info": _json(congelado / "freeze_info.json"), "dataset": _json(dataset_json),
         "cv": _json(avaliacao / "cv_resumo.json"), "resumo": _json(avaliacao / "teste_resumo.json")}
    rotulos = {n: v for n, v in d["dataset"]["labels"].items() if v}
    folds, info = d["frozen"]["folds"], d["info"]
    validacao = [c for f in folds for c in f["val"]]
    if (info["n_test"], info["n_train"], len(folds)) != (len(d["frozen"]["test"]), len(set(validacao)), 5):
        raise ValueError("freeze_info.json nao confere com o split congelado")
    pares = d["crit"].get("side_pairs", [])
    # os dois conjuntos sao recalculados dos arquivos por caso; o resumo so serve para conferir
    for nome, arquivo, ids, resumo in (("cv", "cv_pos_processado_por_caso.csv", validacao, d["cv"]),
                                       ("teste", "teste_por_caso.csv", d["frozen"]["test"], d["resumo"])):
        linhas = _linhas(avaliacao / arquivo, ids, rotulos)
        calculado = summarize(linhas, pares)
        contas = [(calculado["dice"], resumo["dice"])]
        contas += [(r["dice"], resumo["por_rotulo"][n]["dice"]) for n, r in calculado["por_rotulo"].items()]
        if pares:
            contas.append((calculado["troca_lados"], resumo["troca_lados"]))
        if not all(_igual(a, b) for a, b in contas):
            raise ValueError(f"o resumo de {nome} nao confere com {arquivo}")
        d[nome], d["rows_" + nome] = calculado, linhas
    if verdict(d["teste"], d["cv"]["dice"], d["crit"])[0] is not d["resumo"]["satisfatorio"]:
        raise ValueError("o veredito gravado nao confere com os resumos e os criterios congelados")
    return d


def _md(texto) -> str:
    return " ".join(str(texto).split()).replace("|", "\\|")


def _tabela(cabecalho: list[str], linhas: list[list]) -> str:
    out = ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho)]
    return "\n".join(out + ["| " + " | ".join(_md(c) for c in l) + " |" for l in linhas])


def _csv(cabecalho: list[str], linhas: list[list]) -> str:
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(cabecalho)
    # a planilha nao executa um nome de rotulo como formula
    w.writerows([["'" + c if isinstance(c, str) and c[:1] in ("=", "+", "@") else c for c in l] for l in linhas])
    return f.getvalue()


def montar(d: dict, lang: str, opcoes: dict, vereditos: Counter | None) -> dict[str, str]:
    """{nome do arquivo: conteudo}."""
    t = T[lang]
    cv, teste, info, crit = d["cv"], d["teste"], d["info"], d["crit"]

    def num(x) -> str:
        return t["nc"] if x is None or math.isnan(x) else f"{x:.4f}"

    def ic(r) -> str:
        return f"{num(r['ic95'][0])} – {num(r['ic95'][1])}"

    rotulos = {n: v for n, v in d["dataset"]["labels"].items() if v}
    verificada = info["independencia_paciente"] == "verificada pela tabela"
    por_rotulo = [[n, num(cv["por_rotulo"][n]["dice"]), num(cv["por_rotulo"][n]["hd95"]), num(r["dice"]), ic(r), num(r["hd95"]),
                   r["ausentes"], r["sem_hd95"]] for n, r in teste["por_rotulo"].items()]
    cab_rotulo = [t["rotulo"], f"Dice ({t['cv']})", f"HD95 ({t['cv']})", f"Dice ({t['teste']})", f"{t['ic']} ({t['teste']})",
                  f"HD95 ({t['teste']})", t["ausente"], t["sem_hd"]]
    por_caso: dict[str, list[float]] = {}
    for r in d["rows_teste"]:
        por_caso.setdefault(r["caso"], []).append(r["dice"])
    medias = sorted(float(np.nanmean(v)) for v in por_caso.values() if not all(math.isnan(x) for x in v))
    piores = [[i, num(x)] for i, x in enumerate(medias[:5], 1)]
    criterios = []
    for chave in ("test_dice_min", "gap_max_dice_vs_cv", "side_swap_max"):
        if chave in crit:
            observado = {"test_dice_min": teste["dice"], "gap_max_dice_vs_cv": cv["dice"] - teste["dice"],
                         "side_swap_max": teste.get("troca_lados", float("nan"))}[chave]
            ok = verdict(teste, cv["dice"], {chave: crit[chave]})[0]
            criterios.append([t["c_" + chave], crit[chave], num(observado), t["sim"] if ok else t["nao"]])
    geral = verdict(teste, cv["dice"], crit)[0]

    unidade = t["pixels" if d["dataset"]["file_ending"] in (".png", ".bmp", ".tif", ".tiff") else "fisica"]
    origem = info.get("origem_teste")

    def item(nome, valor) -> str:
        return f"- {nome}: {_md(valor) if valor not in (None, '') else t['falta']}"

    s = [f"# {t['titulo']}", f"## {t['intro']}", t["falta"], f"## {t['metodos']}", f"### {t['dados']}",
         "\n".join([item(t["modalidade"], ", ".join(d["dataset"]["channel_names"].values())),
                    item(t["rotulos"], ", ".join(rotulos)), item(t["ntreino"], info["n_train"]),
                    item(t["nteste"], info["n_test"])]),
         f"### {t['divisao']}",
         t["divisao_txt"].format(seed=info["seed"], folds=len(d["frozen"]["folds"]), iguais=len(info["grupos_identicos"])),
         item(t["origem"], t[origem] if origem in ("sorteio", "lista oficial") else None),
         f"{t['indep']}: **{t['verificada'] if verificada else t['nao_verificada']}**.",
         f"### {t['treino']}",
         "\n".join(item(t[k], opcoes.get(k)) for k in ("config", "trainer", "epocas", "parada", "checkpoint", "data", "versao")),
         *([t["otimista"]] if "best" in str(opcoes.get("checkpoint")) else []),
         f"### {t['aval']}", t["aval_txt"].format(unidade=unidade),
         f"## {t['resultados']}",
         "\n".join([f"- {t['geral']}, {t['cv']}: {num(cv['dice'])} ({t['ic']} {ic(cv)}; {cv['n_casos']} {t['casos']}; "
                    f"{cv['casos_sem_rotulo']} {t['sem_rotulo']}). {t['fonte']}: `cv_pos_processado_por_caso.csv`.",
                    f"- {t['geral']}, {t['teste']}: {num(teste['dice'])} ({t['ic']} {ic(teste)}; {teste['n_casos']} {t['casos']}; "
                    f"{teste['casos_sem_rotulo']} {t['sem_rotulo']}). {t['fonte']}: `teste_por_caso.csv`."]),
         _tabela(cab_rotulo, por_rotulo), f"{t['fonte']}: `cv_pos_processado_por_caso.csv`, `teste_por_caso.csv`.",
         f"### {t['criterios']}",
         _tabela([t["criterio"], t["limite"], t["observado"], t["situacao"]], criterios),
         f"**{t['global']}: {t['sim'] if geral else t['nao']}.** {t['fonte']}: `criteria.json`, `teste_por_caso.csv`, `cv_pos_processado_por_caso.csv`.",
         f"### {t['piores']}", _tabela([t["posicao"], "Dice"], piores), f"{t['fonte']}: `teste_por_caso.csv`.",
         f"### {t['revisao']}",
         "\n".join(f"- {t[k]}: {n}" for k, n in sorted(vereditos.items())) + f"\n\n{t['fonte']}: `vereditos.csv`."
         if vereditos is not None else t["falta"],
         f"## {t['disc']}", t["falta"],
         f"## {t['limitacoes']}",
         "\n".join(f"- {x}" for x in [l.format(n=info["n_test"]) for l in t["lim"]]
                   + [t["lim_indep_reg" if verificada else "lim_indep"], t["falta"]]),
         f"## {t['concl']}", t["falta"],
         f"## {t['ia']}", f"{t['ia_txt']} {t['falta']}"]
    return {"report.md": "\n\n".join(s) + "\n", "results_per_label.csv": _csv(cab_rotulo, por_rotulo),
            "worst_cases.csv": _csv([t["posicao"], "Dice"], piores)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for nome in ("--frozen", "--evaluation", "--dataset-json", "--out"):
        ap.add_argument(nome, required=True)
    ap.add_argument("--lang", choices=sorted(T), required=True)
    for nome in ("--config", "--epochs", "--trainer", "--nnunet-version", "--early-stop", "--predicted", "--verdicts"):
        ap.add_argument(nome)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print("--out ja existe e nao esta vazia: nada foi gravado, para nao sobrescrever um rascunho editado")
        return 2
    try:
        dados = _conferir(Path(a.frozen), Path(a.evaluation), Path(a.dataset_json))
        vereditos = None
        if a.verdicts:
            with open(a.verdicts, encoding="utf-8-sig", newline="") as f:
                vereditos = Counter(VEREDITOS.get(r["veredito"].strip().lower(), "outro") for r in csv.DictReader(f))
        opcoes = {"config": a.config, "trainer": a.trainer, "epocas": a.epochs, "versao": a.nnunet_version, "parada": a.early_stop}
        if a.predicted:  # gravado pelo notebook ao prever o teste: prova de qual split e qual checkpoint
            marca = _json(a.predicted)
            if marca["sha256"] != dados["frozen"]["sha256"]:
                raise ValueError("a marca do teste previsto e de outro split ou de outros criterios")
            opcoes.update(checkpoint=marca["checkpoint"], data=marca["ts"])
        arquivos = montar(dados, a.lang, opcoes, vereditos)
        out.mkdir(parents=True, exist_ok=True)
        for nome, conteudo in arquivos.items():
            (out / nome).write_text(conteudo, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError) as e:
        print(f"nada foi gravado: {type(e).__name__}: {e}")
        return 2
    print(f"rascunho em {out}; preencha os campos {T[a.lang]['falta']} e confira cada numero com a fonte indicada")
    return 0


if __name__ == "__main__":
    sys.exit(main())
