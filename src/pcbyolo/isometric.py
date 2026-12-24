"""Vẽ sơ đồ phối cảnh: mỗi bước là một tấm bo nổi, trên mặt là ảnh thật của bước đó.

Quy tắc trình bày: một màu nhấn cho bước quan trọng nhất, nét mảnh, không đổ bóng, tọa độ theo lưới 4 px.
Chữ được đổi thành nét vẽ, ảnh được nhúng thẳng vào tệp, nên SVG hiện giống nhau ở mọi nơi, kể cả trong README trên GitHub.
"""

from __future__ import annotations

import base64
import io
from functools import cached_property
from html import escape
from pathlib import Path

from PIL import Image

LIGHT = {"paper": "#f6f8fd", "dot": "#d3dbec", "ink": "#131d3d", "soft": "#4d587b", "hair": "#7f8cb3", "left": "#dde4f3", "right": "#c3cde6",
         "accent": "#e6ac2f", "accent_ink": "#8a5d00", "good": "#1f54e0", "bad": "#d92b26", "base": "#ffffff"}
DARK = {"paper": "#0f172c", "dot": "#24314f", "ink": "#eaeffb", "soft": "#a9b5d3", "hair": "#6a7aa6", "left": "#24335a", "right": "#1a2646",
        "accent": "#e6ac2f", "accent_ink": "#f0c25c", "good": "#7ea2ff", "bad": "#ff6b61", "base": "#16213c"}


class Font:
    """Một kiểu chữ, có thể nằm trong nhiều tệp chia theo bộ ký tự."""

    def __init__(self, *files: Path):
        self.files = files

    @cached_property
    def faces(self) -> list:
        import uharfbuzz as hb
        from fontTools.ttLib import TTFont

        out = []
        for f in self.files:
            font = TTFont(f)
            font.flavor = None
            raw = io.BytesIO()
            font.save(raw)
            out.append((set(font.getBestCmap()), hb.Font(hb.Face(raw.getvalue()))))
        return out

    def outline(self, text: str, size: float) -> tuple[str, float]:
        """Nét vẽ của dòng chữ (gốc tọa độ ở đầu đường chân chữ) và bề rộng."""
        import uharfbuzz as hb

        runs: list[tuple[int, str]] = []
        for ch in text:
            i = next((k for k, (cmap, _) in enumerate(self.faces) if ord(ch) in cmap), 0)
            if runs and (runs[-1][0] == i or (ch == " " and ord(ch) in self.faces[runs[-1][0]][0])):
                runs[-1] = (runs[-1][0], runs[-1][1] + ch)
            else:
                runs.append((i, ch))
        d, x = [], 0.0
        for i, part in runs:
            font = self.faces[i][1]
            k = size / font.face.upem
            buf = hb.Buffer()
            buf.add_str(part)
            buf.guess_segment_properties()
            hb.shape(font, buf)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                pen: list[str] = []
                ox, oy = x + pos.x_offset * k, -pos.y_offset * k
                p = lambda px, py, ox=ox, oy=oy, k=k: f"{ox + px * k:.2f} {oy - py * k:.2f}"
                funcs = hb.DrawFuncs()
                funcs.set_move_to_func(lambda a, b, _, pen=pen, p=p: pen.append(f"M{p(a, b)}"))
                funcs.set_line_to_func(lambda a, b, _, pen=pen, p=p: pen.append(f"L{p(a, b)}"))
                funcs.set_quadratic_to_func(lambda a, b, c, e, _, pen=pen, p=p: pen.append(f"Q{p(a, b)} {p(c, e)}"))
                funcs.set_cubic_to_func(lambda a, b, c, e, f, g, _, pen=pen, p=p: pen.append(f"C{p(a, b)} {p(c, e)} {p(f, g)}"))
                funcs.set_close_path_func(lambda _, pen=pen: pen.append("Z"))
                font.draw_glyph(info.codepoint, funcs)
                d.append("".join(pen))
                x += pos.x_advance * k
        return "".join(d), x


class Scene:
    def __init__(self, width: int, height: int, theme: dict, regular: Font, bold: Font, title: str, desc: str):
        self.w, self.h, self.t, self.fonts, self.title, self.desc = width, height, theme, {"r": regular, "b": bold}, title, desc
        self.body: list[str] = []
        self.pictures: dict[tuple, str] = {}

    # ---------- phẳng ----------
    def add(self, tag: str, **a) -> None:
        self.body.append(f"<{tag} " + " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in a.items()) + "/>")

    def text(self, s: str, x: float, y: float, size: float = 14, color: str = "ink", weight: str = "r", anchor: str = "start") -> float:
        d, w = self.fonts[weight].outline(s, size)
        x -= {"start": 0, "middle": w / 2, "end": w}[anchor]
        self.add("path", d=d, transform=f"translate({x:.1f} {y:.1f})", fill=self.t.get(color, color))
        return w

    def line(self, points: list[tuple[float, float]], color: str = "hair", width: float = 1, dash: str = "", arrow: bool = False, radius: float = 10) -> None:
        """Đường gấp khúc, góc được bo tròn."""
        d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
        for a, b, c in zip(points, points[1:], points[2:]):
            for p, sign in ((a, "L"), (c, "")):
                n = max(((p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2) ** 0.5, 1e-6)
                r = min(radius, n / 2)
                q = f"{b[0] + (p[0] - b[0]) / n * r:.1f} {b[1] + (p[1] - b[1]) / n * r:.1f}"
                d += f"L{q}Q{b[0]:.1f} {b[1]:.1f} " if sign else q
        end = points[-1]
        d += f"L{end[0]:.1f} {end[1]:.1f}"
        self.add("path", d=d, fill="none", stroke=self.t.get(color, color), stroke_width=width, **({"stroke_dasharray": dash} if dash else {}))
        if arrow:
            p = points[-2]
            n = ((end[0] - p[0]) ** 2 + (end[1] - p[1]) ** 2) ** 0.5
            ux, uy = (end[0] - p[0]) / n, (end[1] - p[1]) / n
            tip = [(end[0], end[1]), (end[0] - 9 * ux - 4 * uy, end[1] - 9 * uy + 4 * ux), (end[0] - 9 * ux + 4 * uy, end[1] - 9 * uy - 4 * ux)]
            self.add("path", d="M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in tip) + "Z", fill=self.t.get(color, color))

    # ---------- phối cảnh ----------
    def at(self, o: tuple[float, float], c: float, x: float, y: float, z: float = 0) -> tuple[float, float]:
        """Điểm (x, y) trên mặt tấm có cạnh 1, cao z pixel. ``o`` là góc trên cùng, ``c`` là nửa bề rộng."""
        return o[0] + (x - y) * c, o[1] + (x + y) * c / 2 - z

    def band(self, a: tuple[float, float], b: tuple[float, float], h: float, color: str, opacity: float = 0.3) -> None:
        """Dải chảy ngang từ a sang b, cao h."""
        (x1, y1), (x2, y2), m = a, b, (a[0] + b[0]) / 2
        self.add("path", d=f"M{x1:.1f} {y1:.1f}C{m:.1f} {y1:.1f} {m:.1f} {y2:.1f} {x2:.1f} {y2:.1f}V{y2 + h:.1f}C{m:.1f} {y2 + h:.1f} {m:.1f} {y1 + h:.1f} {x1:.1f} {y1 + h:.1f}Z",
                 fill=self.t.get(color, color), fill_opacity=opacity)

    def poly(self, pts: list[tuple[float, float]], **a) -> None:
        self.add("path", d="M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z", **a)

    def picture(self, im: Image.Image, quality: int = 84) -> str:
        key = im.size, hash(im.tobytes())
        if key not in self.pictures:
            raw = io.BytesIO()
            im.convert("RGB").save(raw, "JPEG", quality=quality, optimize=True, subsampling=1)
            self.pictures[key] = base64.b64encode(raw.getvalue()).decode()
        return self.pictures[key]

    def plate(self, o, c, im: Image.Image | None = None, box=(0, 0, 1, 1), z: float = 0, thick: float = 7, edge: str = "hair", width: float = 1,
              opacity: float = 1) -> None:
        """Một tấm phẳng: hai mặt bên, mặt trên là ảnh. ``box`` là vị trí trên mặt đế, tính theo cạnh 1."""
        x1, y1, x2, y2 = box
        p = lambda x, y, h=0.0: self.at(o, c, x, y, z + h)
        stroke = {"stroke": self.t.get(edge, edge), "stroke_width": width, "stroke_linejoin": "round"}
        self.body.append(f'<g opacity="{opacity}">' if opacity < 1 else "<g>")
        if thick:
            self.poly([p(x1, y2), p(x2, y2), p(x2, y2, -thick), p(x1, y2, -thick)], fill=self.t["left"], **stroke)
            self.poly([p(x2, y1), p(x2, y2), p(x2, y2, -thick), p(x2, y1, -thick)], fill=self.t["right"], **stroke)
        top = [p(x1, y1), p(x2, y1), p(x2, y2), p(x1, y2)]
        self.poly(top, fill=self.t["base"])
        if im is not None:
            w, h, (ex, ey) = im.width, im.height, top[0]
            sx, sy = (x2 - x1) * c / w, (y2 - y1) * c / h
            data = self.picture(im)
            self.body.append(f'<image width="{w}" height="{h}" preserveAspectRatio="none" transform="matrix({sx:.5f} {sx / 2:.5f} {-sy:.5f} {sy / 2:.5f} '
                             f'{ex:.2f} {ey:.2f})" href="data:image/jpeg;base64,{data}"/>')
        self.poly(top, fill="none", **stroke)
        self.body.append("</g>")

    def frame(self, o, c, box, z: float = 0, color: str = "good", width: float = 2, dash: str = "") -> None:
        x1, y1, x2, y2 = box
        pts = [self.at(o, c, *q, z) for q in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
        self.poly(pts, fill="none", stroke=self.t.get("case", "#fff"), stroke_width=width + 2, stroke_linejoin="round")
        self.poly(pts, fill="none", stroke=self.t.get(color, color), stroke_width=width, stroke_linejoin="round", **({"stroke_dasharray": dash} if dash else {}))

    def column(self, o, c, box, z: float, height: float, color: str) -> None:
        """Cột đứng trong suốt trên một vùng, để chỉ ra lỗi."""
        x1, y1, x2, y2 = box
        col = self.t.get(color, color)
        p = lambda x, y, h: self.at(o, c, x, y, z + h)
        for face, a in (((x1, y2, x2, y2), 0.5), ((x2, y1, x2, y2), 0.34)):
            u1, v1, u2, v2 = face
            self.poly([p(u1, v1, 0), p(u2, v2, 0), p(u2, v2, height), p(u1, v1, height)], fill=col, fill_opacity=a, stroke=col, stroke_width=0.8)
        self.poly([p(x1, y1, height), p(x2, y1, height), p(x2, y2, height), p(x1, y2, height)], fill=col, fill_opacity=0.85, stroke="#fff", stroke_width=0.9)

    def drop(self, o, c, points, low: float, high: float) -> None:
        """Đường gióng nét đứt nối một lớp nổi với lớp dưới."""
        for x, y in points:
            a, b = self.at(o, c, x, y, low), self.at(o, c, x, y, high)
            self.add("path", d=f"M{a[0]:.1f} {a[1]:.1f}V{b[1]:.1f}", stroke=self.t["hair"], stroke_width=1, stroke_dasharray="3 3")

    def svg(self) -> str:
        t = self.t
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" aria-labelledby="t d">'
                f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>'
                f'<defs><pattern id="dots" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="{t["dot"]}"/></pattern></defs>'
                f'<rect width="{self.w}" height="{self.h}" rx="10" fill="{t["paper"]}"/><rect width="{self.w}" height="{self.h}" rx="10" fill="url(#dots)"/>'
                + "".join(self.body) + "</svg>")


class Steps:
    """Các bước xếp thành hàng ba, nối nhau bằng một đường duy nhất."""

    COLUMN, ROW, HALF, LEFT, TOP = 320, 344, 124, 160, 92
    NOTE = 15  # cỡ chữ chú thích

    def __init__(self, scene: Scene):
        self.s = scene

    def origin(self, i: int) -> tuple[float, float]:
        return self.LEFT + (i % 3) * self.COLUMN, self.TOP + (i // 3) * self.ROW

    def connect(self, count: int, focal: int) -> None:
        """Vẽ đường nối trước, để các tấm nằm đè lên."""
        c = self.HALF
        for i in range(count - 1):
            (x, y), (u, v) = self.origin(i), self.origin(i + 1)
            hot = "accent_ink" if i + 1 == focal else "soft"
            if v == y:
                self.s.line([(x + c + 8, y + c / 2), (u - c - 8, v + c / 2)], hot, 1.4, arrow=True)
            else:  # xuống hàng: đi giữa hai hàng rồi vào bước kế từ bên trái
                right, left, mid = x + c + 24, u - c - 24, v - 84
                self.s.line([(x + c + 8, y + c / 2), (right, y + c / 2), (right, mid), (left, mid), (left, v + c / 2), (u - c - 4, v + c / 2)], hot, 1.4, arrow=True)

    def label(self, i: int, name: str, lines: list[str], focal: bool = False) -> None:
        x, y = self.origin(i)
        left, base = x - self.HALF, y + self.HALF + 40
        n = self.s.text(str(i + 1), left, base, 19, "accent_ink" if focal else "soft", "b")
        self.s.text(name, left + n + 9, base, 19, "accent_ink" if focal else "ink", "b")
        for k, row in enumerate(lines):
            self.s.text(row, left, base + 24 + k * 20, self.NOTE, "soft")
