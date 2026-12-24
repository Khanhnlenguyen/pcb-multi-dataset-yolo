"""Sơ đồ phối cảnh phải là SVG hợp lệ, ảnh nằm đúng chỗ trên mặt tấm và chữ Việt đủ nét."""

from pathlib import Path
from xml.etree import ElementTree

import pytest
from PIL import Image

pytest.importorskip("uharfbuzz")
from pcbyolo.isometric import LIGHT, Font, Scene

FONTS = Path(__file__).parents[1] / "docs" / "fonts"
SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def scene():
    regular, bold = Font(FONTS / "Archivo_400Regular.ttf"), Font(FONTS / "Archivo_700Bold.ttf")
    return Scene(400, 300, LIGHT, regular, bold, "Thử", "Bản thử")


def test_vietnamese_text_has_every_glyph(scene):
    font = scene.fonts["r"]
    text = "Sửa nhãn lệch, đứt mạch, gộp ô, chỉ ra lỗi 91%"
    assert all(ord(ch) in font.faces[0][0] for ch in text)
    outline, width = font.outline(text, 15)
    assert outline.count("M") > len(text) and 200 < width < 400


def test_picture_covers_the_top_face(scene):
    im = Image.new("RGB", (40, 20), "green")
    scene.plate((200, 50), 100, im, (0.25, 0.5, 0.75, 1.0))
    image = next(ElementTree.fromstring(scene.svg()).iter(f"{SVG}image"))
    a, b, c, d, e, f = map(float, image.get("transform")[7:-1].split())
    corner = lambda x, y: (a * x + c * y + e, b * x + d * y + f)
    for (x, y), (u, v) in (((0, 0), (0.25, 0.5)), ((40, 0), (0.75, 0.5)), ((40, 20), (0.75, 1.0)), ((0, 20), (0.25, 1.0))):
        assert corner(x, y) == pytest.approx(scene.at((200, 50), 100, u, v), abs=0.05)


def test_two_different_temporary_images_stay_different(scene):
    for color in ("red", "blue"):
        scene.plate((200, 50), 100, Image.new("RGB", (16, 16), color))
    images = [i.get("href") for i in ElementTree.fromstring(scene.svg()).iter(f"{SVG}image")]
    assert len(set(images)) == 2
