// So với bo chuẩn: node --test tests/
import assert from "node:assert/strict";
import test from "node:test";
import { align, inspect, invert, project, toGray } from "../web/golden.mjs";

/** Bo vẽ tay: nền `bg`, đường mạch `fg`, vị trí lấy từ bộ sinh số giả ngẫu nhiên cố định. */
function board(size, bg, fg, extra = () => null) {
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647), lines = [];
  for (let i = 0; i < 22; i++) {
    const x = 0.12 + 0.76 * rnd(), y = 0.12 + 0.76 * rnd(), a = 0.12 + 0.76 * rnd(), b = 0.12 + 0.76 * rnd();
    lines.push([Math.min(x, a), y, Math.max(x, a), y], [a, Math.min(y, b), a, Math.max(y, b)]);
  }
  const copper = (x, y) => extra(x, y) ?? lines.some(([x1, y1, x2, y2]) => x > x1 - 0.007 && x < x2 + 0.007 && y > y1 - 0.007 && y < y2 + 0.007);
  return (matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]) => {
    const rgba = new Uint8ClampedArray(size * size * 4).fill(255);
    for (let j = 0; j < size; j++) {
      for (let i = 0; i < size; i++) {
        const [u, v] = project(matrix, i, j), c = copper(u / size, v / size) ? fg : bg;
        rgba.set(c, (j * size + i) * 4);
      }
    }
    return { rgba, width: size, height: size };
  };
}
const turn = (deg, scale, size, dx = 0, dy = 0) => {
  const a = (deg * Math.PI) / 180, c = Math.cos(a) * scale, s = Math.sin(a) * scale, h = size / 2;
  return [c, s, h - c * h - s * h + dx, -s, c, h + s * h - c * h + dy, 0, 0, 1];
};
const YELLOW = [165, 165, 75], COPPER = [140, 85, 85];
const gray = (b) => toGray(b.rgba, b.width, b.height);

for (const [deg, scale, dx, dy] of [[0, 1, 0, 0], [7, 1.05, 6, -9], [-14, 0.94, -12, 4], [90, 1, 0, 0], [180, 1, 5, 5]]) {
  test(`khớp được bo xoay ${deg}°, tỉ lệ ${scale}`, () => {
    const size = 420, make = board(size, YELLOW, COPPER), m = turn(deg, scale, size, dx, dy);
    const r = align(gray(make()), gray(make(m)));
    for (const [x, y] of [[80, 90], [330, 110], [210, 210], [90, 330], [340, 340]]) {
      const [u, v] = project(r.m, x, y), [p, q] = project(m, x, y);
      assert.ok(Math.hypot(u - p, v - q) < 1, `lệch ${Math.hypot(u - p, v - q).toFixed(2)} px`);
    }
    assert.ok(r.match > 0.8);
  });
}

test("chỉ ra đúng một chỗ đồng dư trên bo bị xoay", () => {
  const size = 480, m = turn(5, 1, size, 4, 3), clean = board(size, YELLOW, COPPER);
  const bad = board(size, YELLOW, COPPER, (x, y) => (Math.hypot(x - 0.06, y - 0.5) < 0.022 ? true : null));
  assert.equal(inspect(clean(), clean(m)).spots.length, 0);
  const { spots } = inspect(clean(), bad(m));
  assert.equal(spots.length, 1);
  const [x, y] = project(invert(m), 0.06 * size, 0.5 * size);
  assert.ok(spots[0].x1 * size < x && spots[0].x2 * size > x && spots[0].y1 * size < y && spots[0].y2 * size > y);
});
