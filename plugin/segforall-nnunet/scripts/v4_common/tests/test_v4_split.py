import json

import pytest

from v4_common.split import assert_disjoint, draw_test, freeze_split, make_folds, verify_frozen

IDS = [f"C_{i:03d}" for i in range(107)]


def test_draw_test_is_order_independent():
    train, test = draw_test(IDS, 21)
    assert (train, test) == draw_test(IDS[::-1], 21)
    assert len(test) == 21 and len(train) == 86
    assert not set(train) & set(test)
    assert sorted(train + test) == IDS


def test_make_folds_sizes():
    train, _ = draw_test(IDS, 21)
    folds = make_folds(train)
    assert [len(f["val"]) for f in folds] == [18, 17, 17, 17, 17]
    vals = [c for f in folds for c in f["val"]]
    assert sorted(vals) == train
    assert all(not set(f["train"]) & set(f["val"]) for f in folds)


def test_assert_disjoint_raises_when_test_id_in_a_fold():
    train, test = draw_test(IDS, 21)
    folds = make_folds(train)
    assert_disjoint(test, folds)
    with pytest.raises(ValueError, match=test[0]):
        assert_disjoint(test, make_folds(train + [test[0]]))


def test_freeze_then_verify_ok_and_edit_criteria_fails(tmp_path):
    train, test = draw_test(IDS, 21)
    folds = make_folds(train)
    crit = tmp_path / "criteria.json"
    crit.write_text(json.dumps({"dice": 0.9}))
    out = tmp_path / "frozen.json"
    h = freeze_split(test, folds, crit, out)
    assert json.loads(out.read_text())["sha256"] == h
    verify_frozen(out, crit)
    crit.write_text(json.dumps({"dice": 0.8}))
    with pytest.raises(ValueError):
        verify_frozen(out, crit)
