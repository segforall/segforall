"""Sorteio do teste, folds de validacao cruzada e congelamento (hash) do split e dos criterios."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def draw_test(ids: list[str], n_test: int, seed: int = 12345) -> tuple[list[str], list[str]]:
    """(treino, teste) ordenados; ordena antes de sortear, entao a ordem de entrada nao importa."""
    ids = sorted(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    test = sorted(ids[i] for i in order[:n_test])
    return sorted(set(ids) - set(test)), test


def make_folds(train_ids: list[str], n_folds: int = 5, seed: int = 12345) -> list[dict[str, list[str]]]:
    """Formato do splits_final.json do nnU-Net."""
    ids = sorted(train_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    folds = []
    for idx in np.array_split(order, n_folds):
        val = sorted(ids[i] for i in idx)
        folds.append({"train": sorted(set(ids) - set(val)), "val": val})
    return folds


def assert_disjoint(test_ids: list[str], folds: list[dict[str, list[str]]]) -> None:
    used = {c for f in folds for c in f["train"] + f["val"]}
    clash = sorted(used & set(test_ids))
    if clash:
        raise ValueError(f"ids de teste presentes nos folds de treino: {clash}")


def _digest(test_ids: list[str], folds: list[dict[str, list[str]]], criteria_path: Path, casos: dict | None = None) -> str:
    dados = {"test": test_ids, "folds": folds, **({"casos": casos} if casos else {})}  # sem casos, o hash das rodadas antigas nao muda
    payload = json.dumps(dados, sort_keys=True).encode()
    return hashlib.sha256(payload + Path(criteria_path).read_bytes()).hexdigest()


def freeze_split(test_ids: list[str], folds: list[dict[str, list[str]]], criteria_path: Path, out_json: Path,
                 casos: dict[str, str] | None = None) -> str:
    """Grava ids e hash (ids + bytes do arquivo de criterios); devolve o hash."""
    assert_disjoint(test_ids, folds)
    h = _digest(sorted(test_ids), folds, criteria_path, casos)
    dados = {"test": sorted(test_ids), "folds": folds, **({"casos": casos} if casos else {}), "sha256": h}
    Path(out_json).write_text(json.dumps(dados, indent=2) + "\n")
    return h


def verify_frozen(out_json: Path, criteria_path: Path) -> None:
    data = json.loads(Path(out_json).read_text())
    if _digest(data["test"], data["folds"], criteria_path, data.get("casos")) != data["sha256"]:
        raise ValueError("split ou criterios mudaram desde o congelamento")
