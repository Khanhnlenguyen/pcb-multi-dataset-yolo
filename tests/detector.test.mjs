// Bản JavaScript phải cho cùng kết quả với bản Python: node --test tests/
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { gunzipSync } from "node:zlib";
import { compare, decode, detect, nms, targetSize, tileTensor, WINDOW, windowStarts } from "../web/detector.mjs";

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

const fixture = at("./fixtures/parity.json");
test("khớp với bản Python trên ảnh thật", { skip: !existsSync(fixture) && "chưa có dữ liệu đối chiếu" }, async (t) => {
  let ort;
  try { ort = await import("onnxruntime-web/wasm"); } catch { t.skip("chưa cài onnxruntime-web"); return; }
  ort.env.wasm.numThreads = 1;
  const { width, height, boxes } = JSON.parse(readFileSync(fixture));
  const rgba = new Uint8ClampedArray(gunzipSync(readFileSync(at("./fixtures/parity.rgba.gz"))));
  const s = await ort.InferenceSession.create(readFileSync(at("../web/models/adapted.onnx")));
  const found = await detect({
    rgba, width, height, conf: 0.25,
    run: async (x) => { const r = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, WINDOW, WINDOW]) }); return r[s.outputNames[0]]; },
  });
  assert.equal(found.length, boxes.length);
  found.sort((a, b) => b.score - a.score).forEach((f, i) => {
    const [x1, y1, x2, y2, score, cls] = boxes[i];
    assert.equal(f.cls, cls);
    assert.ok(Math.abs(f.score - score) < 0.01, `điểm ${f.score} và ${score}`);
    for (const [a, b] of [[f.x1 * width, x1], [f.y1 * height, y1], [f.x2 * width, x2], [f.y2 * height, y2]]) assert.ok(Math.abs(a - b) < 1);
  });
});
