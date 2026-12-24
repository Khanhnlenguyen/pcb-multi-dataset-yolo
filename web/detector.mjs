// Nhận dạng lỗi PCB trong trình duyệt. Các bước giống hệt src/pcbyolo/detector.py.

export const WINDOW = 320;
export const OVERLAP = 80;
const PAD = 114 / 255;
export const BASE = 0.1; // ngưỡng quét; web quét một lần ở mức này, thanh trượt chỉ lọc lại
const EDGE = 4; // khung cách mép ô dưới 4 px được coi là bị cắt
const FLIPS = [[false, false], [true, false], [false, true], [true, true]];
const SMALL_BOARD = 800;
const LARGE_BOARD = 1400;

export const CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"];

export function targetSize(width, height, mode) {
  const longest = Math.max(width, height);
  const goal = mode === "closeup" ? WINDOW : longest <= SMALL_BOARD ? SMALL_BOARD : LARGE_BOARD;
  const s = goal / longest;
  return [Math.max(1, Math.round(width * s)), Math.max(1, Math.round(height * s))];
}

export function windowStarts(length) {
  if (length <= WINDOW) return [0];
  const starts = [];
  for (let v = 0; v < length - WINDOW; v += WINDOW - OVERLAP) starts.push(v);
  starts.push(length - WINDOW);
  return starts;
}

export function nms(boxes, iou = 0.5, inside = 0.7) {
  const order = [...boxes].sort((a, b) => b.score - a.score);
  const keep = [];
  const area = (b) => (b.x2 - b.x1) * (b.y2 - b.y1);
  for (const b of order) {
    const covered = keep.some((k) => {
      if (k.cls !== b.cls) return false;
      const w = Math.max(0, Math.min(k.x2, b.x2) - Math.max(k.x1, b.x1));
      const h = Math.max(0, Math.min(k.y2, b.y2) - Math.max(k.y1, b.y1));
      const inter = w * h;
      return inter / (area(k) + area(b) - inter + 1e-9) > iou || inter / (Math.min(area(k), area(b)) + 1e-9) > inside;
    });
    if (!covered) keep.push(b);
  }
  return keep;
}

/** Cắt một ô từ ảnh RGBA thành tensor 1×3×320×320, giá trị 0..1. `flip` = [lật ngang, lật dọc] cả ảnh trước khi cắt. */
export function tileTensor(rgba, width, height, x0, y0, flip = [false, false]) {
  const plane = WINDOW * WINDOW;
  const out = new Float32Array(3 * plane).fill(PAD);
  const w = Math.min(WINDOW, width - x0);
  const h = Math.min(WINDOW, height - y0);
  for (let y = 0; y < h; y++) {
    const sy = flip[1] ? height - 1 - y - y0 : y + y0;
    for (let x = 0; x < w; x++) {
      const s = (sy * width + (flip[0] ? width - 1 - x - x0 : x + x0)) * 4;
      const d = y * WINDOW + x;
      out[d] = rgba[s] / 255;
      out[plane + d] = rgba[s + 1] / 255;
      out[2 * plane + d] = rgba[s + 2] / 255;
    }
  }
  return out;
}

/** Đọc đầu ra (4 + số lớp) × số khung của YOLO. */
export function decode(data, dims, x0, y0, conf) {
  const [, rows, n] = dims;
  const found = [];
  for (let i = 0; i < n; i++) {
    let cls = 0;
    let score = -1;
    for (let c = 4; c < rows; c++) {
      const v = data[c * n + i];
      if (v > score) { score = v; cls = c - 4; }
    }
    if (score <= conf) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    found.push({ x1: cx - w / 2 + x0, y1: cy - h / 2 + y0, x2: cx + w / 2 + x0, y2: cy + h / 2 + y0, score, cls });
  }
  return found;
}

/** Nối các mảnh của cùng một lỗi bị hai ô kề nhau cắt đôi. `cut` = khung chạm mép trong của ô ở cạnh trái, trên, phải, dưới. */
export function stitch(boxes, gap = 4) {
  const parent = boxes.map((_, i) => i);
  const find = (i) => { while (parent[i] !== i) i = parent[i]; return i; };
  const axes = [["x1", "x2", "y1", "y2", 2, 0], ["y1", "y2", "x1", "x2", 3, 1]]; // nối ngang rồi nối dọc
  boxes.forEach((p, i) => boxes.forEach((q, j) => {
    if (i === j || p.cls !== q.cls) return;
    for (const [a1, a2, c1, c2, end, start] of axes) { // p đứng trước q
      if (!(p.cut[end] && q.cut[start]) || p[a1] >= q[a2] || q[a1] > p[a2] + gap || q[a1] < p[a1]) continue;
      const shared = Math.min(p[c2], q[c2]) - Math.max(p[c1], q[c1]);
      if (shared > 0.5 * Math.min(p[c2] - p[c1], q[c2] - q[c1])) parent[find(j)] = find(i);
    }
  }));
  const out = new Map();
  boxes.forEach((b, i) => {
    const r = find(i), o = out.get(r);
    if (!o) { out.set(r, { ...b }); return; }
    o.x1 = Math.min(o.x1, b.x1); o.y1 = Math.min(o.y1, b.y1); o.x2 = Math.max(o.x2, b.x2); o.y2 = Math.max(o.y2, b.y2); o.score = Math.max(o.score, b.score);
  });
  return [...out.values()];
}

/** Bỏ phiếu giữa các lượt nhìn: khung trùng nhau được lấy trung bình, lỗi chỉ thấy ở ít lượt bị trừ điểm. */
export function fuse(passes, limit = 0.5) {
  const clusters = [];
  for (const b of passes.flat().sort((p, q) => q.score - p.score)) {
    let best = limit, at = null;
    for (const c of clusters) {
      if (c.cls !== b.cls) continue;
      const v = overlap(c, b);
      if (v > best) { best = v; at = c; }
    }
    if (!at) { clusters.push({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2, sum: b.score, cls: b.cls }); continue; }
    const n = at.sum + b.score;
    for (const k of ["x1", "y1", "x2", "y2"]) at[k] = (at[k] * at.sum + b[k] * b.score) / n;
    at.sum = n;
  }
  return clusters.map(({ sum, ...c }) => ({ ...c, score: Math.min(sum / passes.length, 1) }));
}

function overlap(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1), h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - w * h + 1e-9);
}

/** Co giãn điểm từng lớp để ngưỡng tốt nhất của lớp đó rơi đúng 0,5. */
export function calibrate(score, cls, thresholds) {
  if (!thresholds) return score;
  const t = thresholds[cls];
  return score < t ? score / t / 2 : 0.5 + (score - t) / (1 - t) / 2;
}

/**
 * Quét ảnh đã đổi cỡ. `run(tensor)` chạy mô hình và trả về { data, dims }.
 * `careful`: nhìn ảnh ở bốn chiều lật rồi bỏ phiếu. `onWindow(phần đã xong, ô, khung vừa thấy)` để vẽ tiến độ.
 * Khung trả về tính theo tỉ lệ 0..1 của ảnh.
 */
export async function detect({ rgba, width, height, conf = 0.5, run, onWindow, careful = false, thresholds }) {
  const xs = windowStarts(width), ys = windowStarts(height);
  const base = Math.min(conf, BASE), floor = thresholds ? Math.min(...thresholds.map((t) => 2 * base * t)) : base;
  const flips = careful ? FLIPS : FLIPS.slice(0, 1), total = xs.length * ys.length * flips.length;
  const clip = (v, max) => Math.min(Math.max(v, 0), max);
  const passes = [];
  let done = 0;
  for (const flip of flips) {
    const all = [];
    const back = (b) => ({ ...b, ...(flip[0] && { x1: width - b.x2, x2: width - b.x1 }), ...(flip[1] && { y1: height - b.y2, y2: height - b.y1 }) });
    for (const y of ys) {
      for (const x of xs) {
        const { data, dims } = await run(tileTensor(rgba, width, height, x, y, flip));
        const right = x + WINDOW < width, bottom = y + WINDOW < height;
        const seen = nms(decode(data, dims, x, y, careful ? floor * 0.4 : floor)
          .map((b) => ({ ...b, x1: clip(b.x1, width), x2: clip(b.x2, width), y1: clip(b.y1, height), y2: clip(b.y2, height) })))
          .map((b) => ({ ...b, cut: [x > 0 && b.x1 - x < EDGE, y > 0 && b.y1 - y < EDGE, right && x + WINDOW - b.x2 < EDGE, bottom && y + WINDOW - b.y2 < EDGE] }));
        all.push(...seen);
        const part = (b) => ({ x1: b.x1 / width, y1: b.y1 / height, x2: b.x2 / width, y2: b.y2 / height, score: calibrate(b.score, b.cls, thresholds), cls: b.cls });
        onWindow?.(++done / total, part(back({ x1: x, y1: y, x2: Math.min(x + WINDOW, width), y2: Math.min(y + WINDOW, height), score: 0, cls: 0 })), seen.map(back).map(part));
      }
    }
    passes.push(nms(stitch(all)).map(back));
  }
  return (careful ? nms(fuse(passes)) : passes[0])
    .map((b) => ({ x1: b.x1 / width, y1: b.y1 / height, x2: b.x2 / width, y2: b.y2 / height, score: calibrate(b.score, b.cls, thresholds), cls: b.cls }))
    .filter((b) => b.score > conf)
    .sort((a, b) => b.score - a.score);
}

/** So dự đoán với nhãn thật: đúng khi cùng lớp và IoU từ 0,5. */
export function compare(found, truth, size = [1, 1]) {
  const [W, H] = size;
  const iou = (a, b) => {
    const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * W;
    const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1)) * H;
    const area = (k) => (k.x2 - k.x1) * W * (k.y2 - k.y1) * H;
    return (w * h) / (area(a) + area(b) - w * h + 1e-9);
  };
  const used = new Set();
  const marked = [...found].sort((a, b) => b.score - a.score).map((f) => {
    let best = -1, at = -1;
    truth.forEach((t, i) => {
      const v = iou(f, t);
      if (!used.has(i) && t.cls === f.cls && v > best) { best = v; at = i; }
    });
    const correct = best >= 0.5;
    if (correct) used.add(at);
    return { ...f, correct };
  });
  return { marked, missed: truth.filter((_, i) => !used.has(i)), hits: used.size };
}
