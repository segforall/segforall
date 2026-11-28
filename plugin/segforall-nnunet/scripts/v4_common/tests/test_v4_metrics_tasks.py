import numpy as np
import pytest

from v4_common.metrics_tasks import coco_mask_ap, extract_points, match_points, split_instances, tolerance_f1


def line(row, c0=5, c1=25, shape=(30, 40)):
    m = np.zeros(shape, dtype=bool)
    m[row, c0:c1] = True
    return m


def test_tolerance_f1_shifted_line_within_tolerance_is_one_and_far_is_zero():
    near = tolerance_f1(line(11), line(10), tol=3.0)
    assert near["precision"] == near["recall"] == near["f1"] == 1.0
    far = tolerance_f1(line(25), line(10), tol=3.0)
    assert far["f1"] == 0.0


def test_tolerance_f1_empty_cases():
    empty = np.zeros((30, 40), dtype=bool)
    assert np.isnan(tolerance_f1(empty, empty)["f1"])
    assert tolerance_f1(empty, line(10))["f1"] == 0.0 and tolerance_f1(line(10), empty)["f1"] == 0.0


def two_teeth(extra_tiny=False):
    sem = np.zeros((30, 30), dtype=np.uint8)
    sem[3:13, 3:22] = 2
    sem[5:11, 5:11] = 1
    sem[5:11, 14:20] = 1
    if extra_tiny:
        sem[25:27, 25:27] = 1
    return sem


def test_split_instances_separates_two_squares_joined_by_a_boundary_band():
    inst = split_instances(two_teeth())
    assert sorted(np.unique(inst)) == [0, 1, 2]
    assert inst[7, 7] != inst[7, 16] and inst[7, 7] > 0 and inst[7, 16] > 0


def test_split_instances_drops_tiny_components():
    assert sorted(np.unique(split_instances(two_teeth(extra_tiny=True), min_area=30))) == [0, 1, 2]


def blobs(shape=(40, 40)):
    a = np.zeros(shape, dtype=np.int32)
    a[3:13, 3:13] = 1
    a[20:32, 20:32] = 2
    return a


def test_coco_mask_ap_identical_is_one():
    r = coco_mask_ap([blobs(), blobs()], [blobs(), blobs()])
    assert r["AP50"] == pytest.approx(1.0) and r["AP"] == pytest.approx(1.0)


def test_coco_mask_ap_no_predictions_is_zero_and_no_reference_does_not_crash():
    empty = np.zeros((40, 40), dtype=np.int32)
    assert coco_mask_ap([blobs()], [empty]) == {"AP50": 0.0, "AP": 0.0}
    r = coco_mask_ap([empty, blobs()], [blobs(), blobs()])  # 1a imagem sem referencia: so gera falsos positivos
    assert 0.0 <= r["AP50"] < 1.0
    assert np.isnan(coco_mask_ap([empty], [empty])["AP50"])


def disc(shape, x, y, r=3):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return (xx - x) ** 2 + (yy - y) ** 2 <= r**2


def test_extract_points_centroids_and_min_area():
    lab = np.zeros((30, 50), dtype=np.uint8)
    lab[disc((30, 50), 10, 10)] = 1
    lab[disc((30, 50), 30, 12)] = 1
    lab[2:4, 45:47] = 1  # 4 px: abaixo de min_area
    lab[disc((30, 50), 40, 20)] = 2
    pts = extract_points(lab, 1, min_area=10)
    assert pts.shape == (2, 2) and np.allclose(sorted(pts.tolist()), [[10, 10], [30, 12]])
    assert extract_points(lab, 2).shape == (1, 2) and extract_points(lab, 3).shape == (0, 2)


def test_match_points_is_one_to_one_and_tie_stable():
    gt = np.array([[5.0, 0.0]])
    two = match_points(np.array([[0.0, 0.0], [10.0, 0.0]]), gt, radius=10.0)  # empate: 5 px dos dois
    assert (two["tp"], two["fp"], two["fn"]) == (1, 1, 0) and two["mean_error"] == 5.0
    far = match_points(np.array([[100.0, 0.0]]), gt, radius=10.0)
    assert (far["tp"], far["fp"], far["fn"]) == (0, 1, 1)


def test_match_points_mean_error_nan_without_matches():
    r = match_points(np.zeros((0, 2)), np.array([[1.0, 1.0]]))
    assert (r["tp"], r["fp"], r["fn"]) == (0, 0, 1) and np.isnan(r["mean_error"])


def test_coco_mask_ap_accepts_overlapping_reference_masks_as_a_stack():
    shape = (40, 40)
    a, b = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    a[3:15, 3:15] = True
    b[10:22, 10:22] = True  # sobrepoe a
    pred = np.zeros(shape, dtype=np.int32)
    pred[a] = 1
    pred[b & ~a] = 2
    r = coco_mask_ap([np.stack([a, b])], [pred])
    assert 0.0 < r["AP50"] <= 1.0
    assert coco_mask_ap([np.stack([a, b])], [np.zeros(shape, dtype=np.int32)]) == {"AP50": 0.0, "AP": 0.0}
