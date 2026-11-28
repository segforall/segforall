"""Sorteia e congela o teste da mandibula (decisoes 2 a 5 do OBJETIVO.md) e converte para nnU-Net. Rode uma vez."""
import sys
from pathlib import Path

from v4_common.split import draw_test, freeze_split, make_folds
from v4_mandible_prep import case_id, convert, removed_ids

HERE = Path(__file__).parent
src, out = Path(sys.argv[1]), Path(sys.argv[2])
removed = removed_ids(src)
ids = [case_id(n) for n in range(1, 117) if case_id(n) not in removed]
train, test = draw_test(ids, round(0.2 * len(ids)))
freeze_split(test, make_folds(train), HERE / "criteria.json", HERE / "test_list.json")
got = convert(src, out, removed, set(test))
assert got["test"] == test and got["train"] == train
print(f"removidos {sorted(removed)}; treino {len(train)}, teste {len(test)}")
