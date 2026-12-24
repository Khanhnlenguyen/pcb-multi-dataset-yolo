import { BASE, compare, targetSize } from "./detector.mjs";

export const $ = (id) => document.getElementById(id);
export const VI = ["Thiếu lỗ", "Mẻ cạnh mạch", "Đứt mạch", "Chập mạch", "Gai đồng", "Đồng dư"];
export const ABOUT = [
  ["Chân linh kiện không có lỗ khoan.", "Mũi khoan gãy hoặc bỏ sót một điểm khoan.", "Không cắm được linh kiện, hoặc mất nối giữa hai mặt bo."],
  ["Mép đường mạch bị khuyết như vết cắn.", "Dung dịch ăn mòn lấn vào mép đường đồng.", "Đường mạch hẹp lại, dễ nóng và dễ đứt khi dòng lớn đi qua."],
  ["Đường mạch bị ngắt quãng.", "Ăn mòn quá mức, hoặc có bụi và vết xước lúc phủ cản quang.", "Tín hiệu không đi qua được, một phần bo không chạy."],
  ["Hai đường mạch dính vào nhau.", "Ăn mòn chưa hết, còn sót đồng giữa hai đường.", "Hai tín hiệu nối nhau, có thể cháy linh kiện."],
  ["Một mẩu đồng nhọn nhô ra khỏi mép đường mạch.", "Lớp cản quang bị lem hoặc ăn mòn không đều.", "Thu hẹp khoảng cách an toàn, dễ thành chập mạch."],
  ["Mảng đồng nằm ngoài thiết kế.", "Đồng không được ăn mòn hết.", "Gây nhiễu, và chập mạch nếu nằm sát đường khác."],
];
export const MODELS = {
  final: "Cả bốn loại ảnh, học kỹ nhất",
  adapted: "Cả ba loại, thêm bo nền vàng",
  merged: "Cả ba loại ảnh",
  boards: "Ảnh chụp cả bo",
  tiles: "Ảnh cận cảnh",
  deeppcb: "Ảnh quét đen trắng",
};
export const calm = matchMedia("(prefers-reduced-motion: reduce)");
export const num = (v, d = 2) => v.toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
export const int = (v) => v.toLocaleString("vi-VN");
export const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (k in e && k !== "list") e[k] = v; else e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
export const svg = (tag, attrs = {}, parent) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.append(e);
  return e;
};

export async function picture(src, alt = "") {
  const img = new Image();
  img.src = src; img.alt = alt;
  await img.decode();
  return img;
}
/** Điểm ảnh RGBA của ảnh đã đổi về cỡ w × h. */
export function pixels(img, w = img.naturalWidth, h = img.naturalHeight) {
  const g = el("canvas", { width: w, height: h }).getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, w, h);
  return { rgba: g.getImageData(0, 0, w, h).data, width: w, height: h };
}

/* ---------- Mô hình chạy trong worker ---------- */
const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
const waiting = new Map();
let seq = 0;
worker.onmessage = ({ data }) => {
  const job = waiting.get(data.id);
  if (!job) return;
  if (data.type === "done") { waiting.delete(data.id); job.resolve(data); }
  else if (data.type === "error") { waiting.delete(data.id); job.reject(new Error(data.message)); }
  else job.progress?.(data);
};
/** Quét một lần ở ngưỡng thấp nhất; thanh trượt chỉ lọc lại kết quả. */
export function detectIn(img, { model = "final", mode = "board", careful = false, progress } = {}) {
  const id = ++seq, p = pixels(img, ...targetSize(img.naturalWidth, img.naturalHeight, mode));
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject, progress });
    worker.postMessage({ id, model, conf: BASE, careful, ...p }, [p.rgba.buffer]);
  });
}

/** Lọc theo ngưỡng và đối chiếu với nhãn thật nếu có. */
export function judge(found, truth, img, conf) {
  const kept = found.filter((b) => b.score >= conf);
  if (!truth) return { items: kept, missed: [], hits: null, wrong: 0 };
  const r = compare(kept, truth, [img.naturalWidth, img.naturalHeight]);
  return { items: r.marked, missed: r.missed, hits: r.hits, wrong: r.marked.filter((b) => !b.correct).length };
}

/** Vẽ khung lên ảnh. `marks`: [{x1, y1, x2, y2, kind, title, onclick}], tọa độ 0..1. */
export function overlay(host, img, marks, animate = false) {
  host.querySelector("svg.marks")?.remove();
  const W = img.naturalWidth, H = img.naturalHeight, pad = Math.max(W, H) * 0.005;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: `marks${animate && !calm.matches ? " pop" : ""}`, "aria-hidden": "true" }, host);
  marks.forEach((b, i) => {
    const g = svg("g", { style: `--i:${i}` }, s);
    const r = { x: b.x1 * W - pad, y: b.y1 * H - pad, width: (b.x2 - b.x1) * W + 2 * pad, height: (b.y2 - b.y1) * H + 2 * pad };
    svg("rect", { ...r, class: "halo" }, g);
    const e = svg("rect", { ...r, class: `mark ${b.kind}`, pathLength: b.kind === "miss" ? 0 : 100 }, g);
    if (b.kind === "miss") e.removeAttribute("pathLength");
    if (b.title) svg("title", {}, e).textContent = b.title;
    if (b.onclick) { g.classList.add("hit"); g.onclick = b.onclick; }
  });
  return s;
}

/** Ảnh cắt quanh một khung, để làm hình nhỏ trong danh sách. */
export function crop(img, b, size = 96, margin = 1.1) {
  const W = img.naturalWidth, H = img.naturalHeight, c = el("canvas", { width: size, height: size }), g = c.getContext("2d");
  const side = Math.max((b.x2 - b.x1) * W, (b.y2 - b.y1) * H, Math.max(W, H) * 0.03) * (1 + margin);
  const x = ((b.x1 + b.x2) / 2) * W - side / 2, y = ((b.y1 + b.y2) / 2) * H - side / 2;
  g.fillStyle = "#cbd3e6"; g.fillRect(0, 0, size, size);
  g.drawImage(img, x, y, side, side, 0, 0, size, size);
  return c;
}

export function save(content, name, type = "text/plain;charset=utf-8") {
  const a = el("a", { href: URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
/** CSV mở được ngay bằng Excel bản tiếng Việt: dấu chấm phẩy và BOM. */
export const csv = (rows) => "\ufeff" + rows.map((r) => r.map((v) => `"${String(v).replaceAll('"', '""')}"`).join(";")).join("\r\n");

export function tooltip(host) {
  const t = el("div", { className: "tip" });
  host.append(t);
  return {
    show(x, y, text) { t.textContent = text; t.style.left = `${x}px`; t.style.top = `${y}px`; t.classList.add("on"); },
    hide() { t.classList.remove("on"); },
  };
}

/** Chỉ chạy vòng vẽ khi phần tử đang hiện trên màn hình. */
export function whileVisible(node, draw) {
  let on = false, raf = 0;
  const loop = (t) => { draw(t); raf = on ? requestAnimationFrame(loop) : 0; };
  new IntersectionObserver(([e]) => {
    on = e.isIntersecting && !calm.matches;
    if (on && !raf) raf = requestAnimationFrame(loop);
    if (e.isIntersecting && calm.matches) draw(0);
  }).observe(node);
}
