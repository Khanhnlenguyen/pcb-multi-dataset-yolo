// Bản JavaScript phải cho cùng kết quả với bản Python: node --test tests/
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { calibrate, compare, decode, detect, fuse, nms, stitch, targetSize, tileTensor, WINDOW, windowStarts } from "../web/detector.mjs";

const at = (p) => new URL(p, import.meta.url);

test("các ô phủ kín ảnh", () => {
  for (const n of [1, 320, 321, 560, 800, 1044, 1400]) {
    const s = windowStarts(n);
    assert.equal(s[0], 0);
    assert.ok(s.at(-1) + WINDOW >= n);
    for (let i = 1; i < s.length; i++) assert.ok(s[i] - s[i - 1] <= WINDOW);
  }
});

test("đổi cỡ giữ tỉ lệ", () => {
  assert.deepEqual(targetSize(640, 640, "board"), [800, 800]);
  assert.deepEqual(targetSize(2700, 3900, "board"), [969, 1400]);
  assert.deepEqual(targetSize(640, 320, "closeup"), [320, 160]);
});

test("NMS bỏ khung trùng và mảnh khung, giữ lớp khác", () => {
  const b = (x1, y1, x2, y2, score, cls) => ({ x1, y1, x2, y2, score, cls });
  const kept = nms([b(0, 0, 10, 10, 0.9, 0), b(1, 0, 11, 10, 0.8, 0), b(0, 0, 10, 10, 0.7, 1), b(2, 2, 6, 6, 0.6, 0), b(50, 50, 60, 60, 0.5, 0)]);
  assert.deepEqual(kept.map((k) => k.score), [0.9, 0.7, 0.5]);
});

test("ảnh nhỏ hơn một ô được đệm xám", () => {
  const t = tileTensor(new Uint8ClampedArray(4 * 2 * 2).fill(255), 2, 2, 0, 0);
  assert.equal(t[0], 1);
  assert.ok(Math.abs(t[2] - 114 / 255) < 1e-6);
});

test("đọc đầu ra YOLO", () => {
  const out = decode(new Float32Array([10, 20, 10, 20, 4, 4, 6, 6, 0.1, 0.9, 0.8, 0.2]), [1, 6, 2], 100, 200, 0.5);
  assert.equal(out.length, 2);
  assert.deepEqual([out[0].cls, out[1].cls], [1, 0]);
  assert.equal(out[0].x1, 108);
});

test("đối chiếu với nhãn thật", () => {
  const t = [{ x1: 0, y1: 0, x2: 0.1, y2: 0.1, cls: 0 }, { x1: 0.5, y1: 0.5, x2: 0.6, y2: 0.6, cls: 1 }];
  const r = compare([{ ...t[0], score: 0.9 }, { ...t[0], score: 0.8 }, { ...t[1], cls: 2, score: 0.7 }], t);
  assert.equal(r.hits, 1);
  assert.equal(r.missed.length, 1);
  assert.deepEqual(r.marked.map((m) => m.correct), [true, false, false]);
});

test("nối dải đồng bị hai ô cắt đôi, không nối hai lỗi khác nhau", () => {
  const top = { x1: 100, y1: 180, x2: 116, y2: 320, score: 0.8, cls: 5, cut: [false, false, false, true] };
  const bottom = { x1: 101, y1: 240, x2: 117, y2: 430, score: 0.6, cls: 5, cut: [false, true, false, false] };
  const [one, ...rest] = stitch([top, bottom]);
  assert.equal(rest.length, 0);
  assert.deepEqual([one.x1, one.y1, one.x2, one.y2, one.score], [100, 180, 117, 430, 0.8]);
  assert.equal(stitch([top, { ...bottom, cls: 4 }]).length, 2);
  assert.equal(stitch([top, { ...bottom, x1: 140, x2: 156 }]).length, 2);
});

test("bỏ phiếu: lỗi thấy ở mọi lượt giữ điểm, lỗi thấy một lượt bị trừ", () => {
  const b = (x, score) => ({ x1: x, y1: 0, x2: x + 10, y2: 10, score, cls: 0 });
  const out = fuse([[b(0, 0.8)], [b(1, 0.8)], [b(0, 0.8), b(50, 0.8)], [b(1, 0.8)]]).sort((p, q) => q.score - p.score);
  assert.equal(out.length, 2);
  assert.ok(Math.abs(out[0].score - 0.8) < 1e-9 && Math.abs(out[0].x1 - 0.5) < 1e-9);
  assert.ok(Math.abs(out[1].score - 0.2) < 1e-9);
});

test("hiệu chỉnh đưa ngưỡng của từng lớp về 0,5 và giữ thứ tự", () => {
  const t = [0.2, 0.6];
  assert.equal(calibrate(0.2, 0, t), 0.5);
  assert.equal(calibrate(0.6, 1, t), 0.5);
  assert.equal(calibrate(1, 0, t), 1);
  assert.ok(calibrate(0.1, 0, t) < calibrate(0.15, 0, t));
  assert.equal(calibrate(0.37, 0, undefined), 0.37);
});

const fixture = at("./fixtures/parity.json");
for (const mode of ["fast", "careful"]) {
  test(`khớp với bản Python trên ảnh thật, chế độ ${mode}`, { skip: !existsSync(fixture) && "chưa có dữ liệu đối chiếu" }, async (t) => {
    let ort;
    try { ort = await import("onnxruntime-web/wasm"); } catch { t.skip("chưa cài onnxruntime-web"); return; }
    ort.env.wasm.numThreads = 1;
    const { model, width, height, [mode]: { thresholds, boxes } } = JSON.parse(readFileSync(fixture));
    const rgba = new Uint8ClampedArray(gunzipSync(readFileSync(at("./fixtures/parity.rgba.gz"))));
    const s = await ort.InferenceSession.create(readFileSync(at(`../web/models/${model}.onnx`)));
    const windows = [];
    const found = await detect({
      rgba, width, height, conf: 0.1, careful: mode === "careful", thresholds: thresholds ?? undefined, onWindow: (p) => windows.push(p),
      run: async (x) => { const r = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, WINDOW, WINDOW]) }); return r[s.outputNames[0]]; },
    });
    assert.equal(windows.at(-1), 1);
    assert.equal(found.length, boxes.length);
    found.forEach((f, i) => {
      const [x1, y1, x2, y2, score, cls] = boxes[i];
      assert.equal(f.cls, cls);
      assert.ok(Math.abs(f.score - score) < 0.01, `điểm ${f.score} và ${score}`);
      for (const [a, b] of [[f.x1 * width, x1], [f.y1 * height, y1], [f.x2 * width, x2], [f.y2 * height, y2]]) assert.ok(Math.abs(a - b) < 1);
    });
  });
}
