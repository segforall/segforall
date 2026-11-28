import numpy as np

from v4_common.metrics import bootstrap_ci, confusion, dice, hd95, side_swap_fraction


def cube(shift=0, n=20):
    a = np.zeros((n, n, n), dtype=np.uint8)
    a[5 + shift : 10 + shift, 5:10, 5:10] = 1
    return a


def test_dice_identical_is_one():
    assert dice(cube(), cube(), 1) == 1.0


def test_dice_both_empty_is_nan_and_one_empty_is_zero():
    z = np.zeros((4, 4, 4), dtype=np.uint8)
    assert np.isnan(dice(z, z, 1))
    assert dice(z, cube(n=4)[:4, :4, :4] * 0 + 1, 1) == 0.0


def test_hd95_shifted_cube_equals_shift():
    assert hd95(cube(2), cube(0), 1, (1.0, 1.0, 1.0)) == 2.0


def test_hd95_empty_is_nan_not_error():
    z = np.zeros((6, 6, 6), dtype=np.uint8)
    assert np.isnan(hd95(z, cube(n=6), 1, (1.0, 1.0, 1.0)))
    assert np.isnan(hd95(z, z, 1, (1.0, 1.0, 1.0)))


def test_bootstrap_ci_contains_mean_and_ignores_nan():
    vals = [0.9, 0.92, 0.95, np.nan, 0.88, 0.93]
    lo, hi = bootstrap_ci(vals, n=2000)
    mean = np.nanmean(vals)
    assert lo <= mean <= hi and 0.85 < lo and hi < 0.97


def test_side_swap_fraction():
    gt = np.concatenate([np.full(100, 1), np.full(100, 2)])
    pred = gt.copy()
    pred[:10] = 2
    conf = confusion(pred, gt, 3)
    assert conf[1, 2] == 10
    assert side_swap_fraction(conf, ((1, 2),)) == 10 / 200


def test_bootstrap_ci_empty_or_all_nan_is_nan_not_error():
    for vals in ([], [np.nan, np.nan]):
        lo, hi = bootstrap_ci(vals, n=100)
        assert np.isnan(lo) and np.isnan(hi)
