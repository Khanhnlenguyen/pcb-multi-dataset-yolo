// Nhận dạng lỗi PCB trong trình duyệt. Các bước giống hệt src/pcbyolo/detector.py.

export const WINDOW = 320;
export const OVERLAP = 80;
const PAD = 114 / 255;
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

/** Cắt một ô từ ảnh RGBA thành tensor 1×3×320×320, giá trị 0..1. */
export function tileTensor(rgba, width, height, x0, y0) {
  const plane = WINDOW * WINDOW;
  const out = new Float32Array(3 * plane).fill(PAD);
  const w = Math.min(WINDOW, width - x0);
  const h = Math.min(WINDOW, height - y0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = ((y + y0) * width + x + x0) * 4;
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

/**
 * Quét ảnh đã đổi cỡ. `run(tensor)` chạy mô hình và trả về { data, dims }.
 * Khung trả về tính theo tỉ lệ 0..1 của ảnh.
 */
export async function detect({ rgba, width, height, conf = 0.25, run, onProgress }) {
  const xs = windowStarts(width);
  const ys = windowStarts(height);
  const all = [];
  let done = 0;
  for (const y of ys) {
    for (const x of xs) {
      const { data, dims } = await run(tileTensor(rgba, width, height, x, y));
      all.push(...decode(data, dims, x, y, conf));
      onProgress?.(++done / (xs.length * ys.length));
    }
  }
  const clip = (v, max) => Math.min(Math.max(v, 0), max) / max;
  const clipped = all.map((b) => ({ ...b, x1: clip(b.x1, width) * width, x2: clip(b.x2, width) * width, y1: clip(b.y1, height) * height, y2: clip(b.y2, height) * height }));
  return nms(clipped).map((b) => ({ x1: b.x1 / width, y1: b.y1 / height, x2: b.x2 / width, y2: b.y2 / height, score: b.score, cls: b.cls }));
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
