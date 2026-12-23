import cv2
import numpy as np

from pcbyolo.designs import RELATED, SAME, copper, groups, similarity, split_designs


def traces(seed, defect=None):
    """Bo nền vàng với đường mạch đồng; ``defect`` là vị trí một vết đứt."""
    rng = np.random.default_rng(seed)
    im = np.full((520, 700, 3), (75, 165, 165), np.uint8)
    cv2.rectangle(im, (40, 40), (660, 480), (85, 85, 140), 5)
    for _ in range(26):
        x, y = int(rng.integers(60, 640)), int(rng.integers(60, 460))
        a, b = int(rng.integers(60, 640)), int(rng.integers(60, 460))
        cv2.line(im, (x, y), (a, y), (85, 85, 140), 6)
        cv2.line(im, (a, y), (a, b), (85, 85, 140), 6)
    if defect:
        cv2.circle(im, defect, 9, (75, 165, 165), -1)
    return im


def test_same_design_is_found_through_rotation_and_defects():
    images = [traces(1), cv2.rotate(traces(1, (300, 40)), cv2.ROTATE_90_CLOCKWISE), cv2.rotate(traces(1, (40, 200)), cv2.ROTATE_180), traces(2), traces(3)]
    sim = similarity([copper(im) for im in images])
    assert sim[0, 1] > SAME and sim[0, 2] > SAME
    assert sorted(map(sorted, groups(sim, SAME))) == [[0, 1, 2], [3], [4]]


def test_split_never_shares_a_design(tmp_path):
    n = 0
    for design in range(10):
        for copy, split in enumerate(("train", "test")):
            folder = tmp_path / split / "images"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"pcb_{n:03d}.jpg"), traces(design, (120 + 200 * copy, 40)))
            n += 1
    parts, stats = split_designs(tmp_path)
    assert stats["images"] == 20 and stats["designs"] == 10 and stats["original_test_leaked"] == 10
    where = {int(p.stem[-3:]) // 2: s for s, files in parts.items() for p in files}
    assert all(where[int(p.stem[-3:]) // 2] == s for s, files in parts.items() for p in files)
    assert len(parts["test"]) >= 4 and sum(map(len, parts.values())) == 20
    assert RELATED < SAME
