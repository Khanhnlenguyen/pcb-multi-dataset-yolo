import cv2
import numpy as np
import pytest

from pcbyolo.audit import misplaced
from pcbyolo.dataset import HOLDOUT, crop_labels, split_of
from pcbyolo.lineage import board_of_hripcb, board_of_tile, leakage, tile_index
from pcbyolo.repair import features, register, repair_group, shift, tilt, warp_labels
from pcbyolo.yolo_io import by_origin, origin, read_labels, write_labels


def fake_board(seed=0, size=640):
    """Bo mạch giả: chân tròn và đường mạch thẳng đứng, nằm ngang trên nền xám."""
    rng = np.random.default_rng(seed)
    im = np.full((size, size, 3), 150, np.uint8)
    cv2.rectangle(im, (30, 30), (size - 30, size - 30), (20, 110, 20), -1)
    for _ in range(70):
        x, y = rng.integers(60, size - 60, 2)
        n = int(rng.integers(20, 120))
        end = (int(min(x + n, size - 40)), int(y)) if rng.random() < 0.5 else (int(x), int(min(y + n, size - 40)))
        cv2.line(im, (int(x), int(y)), end, (40, 160, 40), 4)
        cv2.circle(im, (int(x), int(y)), int(rng.integers(5, 10)), (180, 190, 200), -1)
        cv2.circle(im, (int(x), int(y)), 2, (20, 20, 20), -1)
    return im


def rotated(im, angle):
    M = cv2.getRotationMatrix2D((320, 320), angle, 0.86)
    return cv2.warpAffine(im, M, (640, 640), borderValue=(150, 150, 150)), M


LABELS = np.array([[0, 0.30, 0.40, 0.04, 0.04], [3, 0.70, 0.25, 0.05, 0.03], [5, 0.55, 0.80, 0.03, 0.05]])


def test_origin_strips_copies_and_hashes():
    assert origin("bal_3_17_00041_test_jpg.rf.0123abcd.jpg") == "00041_test_jpg"
    assert origin("04_short_05_jpg.rf.ff00.jpg") == "04_short_05_jpg"


def test_labels_roundtrip(tmp_path):
    write_labels(tmp_path / "a.txt", LABELS)
    assert np.allclose(read_labels(tmp_path / "a.txt"), LABELS)
    assert read_labels(tmp_path / "khong_co.txt").shape == (0, 5)


@pytest.mark.parametrize("angle", [-11, 5, 14])
def test_tilt_sees_rotation(angle):
    im, _ = rotated(fake_board(), angle)
    assert abs(abs(tilt(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))) - abs(angle)) < 1.1


def test_register_recovers_transform():
    im = fake_board()
    turned, M = rotated(im, 9)
    found, inliers = register(features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), features(cv2.cvtColor(turned, cv2.COLOR_BGR2GRAY)))
    assert inliers > 25
    p = np.array([[200, 200], [450, 300]])
    assert np.allclose(p @ found[:, :2].T + found[:, 2], p @ M[:, :2].T + M[:, 2], atol=1.0)


def test_repair_group_moves_boxes_onto_defects(tmp_path):
    """Dựng lại đúng lỗi của HRIPCB: ảnh bị xoay nhưng nhãn vẫn là nhãn của ảnh thẳng."""
    im = fake_board()
    turned, M = rotated(im, 10)
    mirrored = cv2.flip(turned, 1)
    paths = {}
    for name, img in {"thang": im, "xoay": turned, "lat": mirrored}.items():
        p = tmp_path / "train" / "images" / f"01_short_01_jpg.rf.{name}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        write_labels(tmp_path / "train" / "labels" / f"{p.stem}.txt", LABELS)
        paths[name] = p
    out = {r.image: r for r in repair_group([paths["thang"], paths["xoay"]], [paths["lat"]])}
    assert not out[paths["thang"]].wrong
    truth = LABELS[:, 1:3] * 640 @ M[:, :2].T + M[:, 2]
    for name in ("xoay", "lat"):
        r = out[paths[name]]
        want = truth if name == "xoay" else np.column_stack([639 - truth[:, 0], truth[:, 1]])
        assert r.wrong and r.shift_px > 20
        assert np.abs(r.labels[:, 1:3] * 640 - want).max() < 2


def test_warp_drops_boxes_outside():
    M = np.array([[1, 0, 300], [0, 1, 0]], float)
    assert len(warp_labels(M, LABELS, 640)) == 1


def test_shift_handles_missing_boxes():
    assert shift(LABELS, LABELS, 640) == 0
    assert shift(LABELS, LABELS[:2], 640) is None


def test_misplaced_counts_unmatchable_boxes():
    moved = LABELS.copy()
    moved[0, 1] += 0.1
    assert misplaced(LABELS, LABELS) == 0
    assert misplaced(moved, LABELS) == 1


def test_tiles_map_back_to_boards():
    names = ["04_short_02_jpg", "01_short_02_jpg", "01_short_10_jpg", "01_spur_01_jpg"]
    index = tile_index(names)
    assert index[("short", 1)] == "01_short_02_jpg"
    assert index[("short", 3)] == "04_short_02_jpg"
    assert board_of_tile("short3_y540_x0_jpg", index) == "04"
    assert board_of_hripcb("12_spurious_copper_05_jpg") == "12"


def test_leakage():
    rows = {"a": ("train", "x"), "b": ("valid", "x"), "c": ("valid", "y"), "d": ("test", "z")}
    assert leakage(rows) == {"valid": 0.5, "test": 0.0}


def test_holdout_boards_never_overlap():
    for domain in HOLDOUT.values():
        assert not domain["test"] & domain["valid"]
    # Ảnh cả bo và ảnh cận cảnh chụp cùng mười bo, nên phải để dành cùng những bo như nhau.
    assert HOLDOUT["boards"] == HOLDOUT["tiles"]
    assert split_of("boards", "05") == split_of("tiles", "05") == "test"
    assert split_of("deeppcb", "00041") == "train"


def test_crop_labels_drops_cut_boxes():
    inside = crop_labels(np.array([[2, 100 / 640, 100 / 640, 20 / 640, 20 / 640]]), 0, 0, 256, 640)
    assert np.allclose(inside, [[2, 100 / 256, 100 / 256, 20 / 256, 20 / 256]])
    assert len(crop_labels(np.array([[2, 256 / 640, 100 / 640, 40 / 640, 20 / 640]]), 0, 0, 256, 640)) == 0


def test_by_origin_groups_variants(tmp_path):
    for n in ("a_jpg.rf.01.jpg", "a_jpg.rf.02.jpg", "b_jpg.rf.03.jpg"):
        p = tmp_path / "train" / "images" / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    assert {k: len(v) for k, v in by_origin(tmp_path).items()} == {"a_jpg": 2, "b_jpg": 1}
