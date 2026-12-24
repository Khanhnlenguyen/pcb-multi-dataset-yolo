import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcbyolo.detector import WINDOW, Detector, calibrate, draw, fuse, nms, stitch, target_size, window_starts
from pcbyolo.evaluate import average_precision, match

WEB = Path(__file__).parents[1] / "web"
MODELS = sorted((WEB / "models").glob("*.onnx"))


@pytest.mark.parametrize("length", [1, 319, 320, 321, 560, 800, 1044, 1400])
def test_windows_cover_every_pixel(length):
    seen = np.zeros(length, bool)
    for s in window_starts(length):
        assert s >= 0
        seen[s:s + WINDOW] = True
    assert seen.all()


def test_target_size_keeps_ratio():
    assert target_size(640, 640, "closeup") == (320, 320)
    assert target_size(640, 640, "board") == (800, 800)
    assert target_size(2700, 3900, "board") == (969, 1400)


def test_nms_keeps_other_classes_and_drops_fragments():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [2, 2, 6, 6], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7, 0.6, 0.5]), np.array([0, 0, 1, 0, 0]))
    assert keep == [0, 2, 4]


def test_average_precision_known_values():
    assert average_precision(np.array([True, True]), np.array([0.9, 0.8]), 2) == pytest.approx(1)
    assert average_precision(np.array([False, True]), np.array([0.9, 0.8]), 1) == pytest.approx(0.5)
    assert average_precision(np.array([True]), np.array([0.9]), 2) == pytest.approx(51 / 101)
    assert average_precision(np.zeros(0, bool), np.zeros(0), 3) == 0


def test_match_uses_each_truth_once():
    truth = np.array([[0, 0, 10, 10]], float)
    hit = match(np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), truth)
    assert hit[0].all() and not hit[1].any()


def test_stitch_joins_a_strip_cut_by_two_windows():
    boxes = np.array([[100, 180, 116, 320, 0.8, 5], [101, 240, 117, 430, 0.6, 5]], float)
    cut = np.array([[0, 0, 0, 1], [0, 1, 0, 0]], bool)
    assert stitch(boxes, cut).tolist() == [[100, 180, 117, 430, 0.8, 5]]
    boxes[1, 5] = 4
    assert len(stitch(boxes, cut)) == 2
    assert stitch(np.zeros((0, 6)), np.zeros((0, 4), bool)).shape == (0, 6)


def test_fuse_lowers_the_score_of_a_single_vote():
    a, b, lone = [0, 0, 10, 10, 0.8, 0], [1, 0, 11, 10, 0.8, 0], [50, 0, 60, 10, 0.8, 0]
    out = fuse([np.array([a], float), np.array([b], float), np.array([a, lone], float), np.array([b], float)])
    out = out[np.argsort(-out[:, 4])]
    assert out[0] == pytest.approx([0.5, 0, 10.5, 10, 0.8, 0]) and out[1, 4] == pytest.approx(0.2)


def test_calibrate_puts_each_threshold_at_one_half():
    s = calibrate(np.array([0.2, 0.6, 1.0]), np.array([0, 1, 0]), [0.2, 0.6])
    assert s == pytest.approx([0.5, 0.5, 1])


@pytest.mark.skipif(not MODELS, reason="chưa có mô hình ONNX")
@pytest.mark.parametrize("model", MODELS, ids=lambda p: p.stem)
def test_model_finds_defects_on_its_own_kind_of_image(model):
    kind = {"boards": "bo-", "tiles": "can-canh-", "deeppcb": "nhi-phan-", "merged": "can-canh-", "adapted": "ngoai-", "final": ""}[model.stem]
    lab = json.loads((WEB / "data" / "samples.json").read_text())["lab"]
    detector, hits, total = Detector(model, threads=1), 0, 0
    for s in (s for s in lab if s["id"].startswith(kind)):
        im = Image.open(WEB / "samples" / f"{s['id']}.jpg")
        found = detector(im, 0.4, s["mode"])
        assert draw(im, found).size == im.size
        for t in s["truth"]:
            cx, cy = (t["x1"] + t["x2"]) / 2 * im.width, (t["y1"] + t["y2"]) / 2 * im.height
            hits += any(d.cls == t["cls"] and d.box[0] <= cx <= d.box[2] and d.box[1] <= cy <= d.box[3] for d in found)
            total += 1
    assert hits / total >= 0.5


@pytest.mark.skipif(not (WEB / "data" / "results.json").exists(), reason="chưa có kết quả")
def test_results_are_consistent():
    r = json.loads((WEB / "data" / "results.json").read_text())
    assert r["ablation"]["repaired"] == r["cross"]["boards"]["boards"]
    assert r["ablation"]["original"]["images"] == r["ablation"]["repaired"]["images"]
    assert abs(r["midterm"]["ceiling"] + r["audit"]["merged"]["valid"]["misplaced_ratio"] - 1) < 1e-9
    assert max(r["midterm"]["recall_by_epoch"]) < r["midterm"]["ceiling"]
