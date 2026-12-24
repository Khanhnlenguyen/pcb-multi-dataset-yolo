// Phần câu chuyện: biểu đồ, dòng ảnh, bản đồ dữ liệu, bảng chấm chéo.
import { $, MODELS, VI, calm, el, int, num, svg, tooltip, whileVisible } from "./ui.mjs";
import { CLASSES } from "./detector.mjs";

const INK = "#131d3d", BLUE = "#1f54e0", MASK = "#1c3f9f", RED = "#d92b26", GOLD = "#e6ac2f", GREEN = "#12805c";
// Vẽ theo bề rộng thật của khung chứa, để chữ không bị thu nhỏ trên điện thoại.
const chartWidth = (host) => { host.replaceChildren(); return Math.max(300, Math.min(680, Math.round(host.clientWidth))); };

function ceilingChart(results) {
  const host = $("ceiling"), d = results.midterm.recall_by_epoch, top = results.midterm.ceiling;
  const W = chartWidth(host), H = Math.round(W * 0.3) + 160, L = 44, R = 118, T = 18, B = 40, y0 = 0.55, y1 = 0.8;
  const x = (e) => L + ((e - 1) / (d.length - 1)) * (W - L - R), y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Recall của YOLO26m tăng từ ${num(d[0] * 100, 1)}% lên ${num(d.at(-1) * 100, 1)}% sau ${d.length} epoch, gần chạm trần ${num(top * 100, 1)}%` }, host);
  svg("rect", { x: L, y: T, width: W - L - R, height: y(top) - T, class: "beyond" }, s);
  for (const v of [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]) {
    svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }, s);
    svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, s).textContent = `${Math.round(v * 100)}%`;
  }
  for (const e of [1, 10, 20, 30, 40, 55]) svg("text", { x: x(e), y: H - 16, "text-anchor": "middle" }, s).textContent = e;
  svg("text", { x: (L + W - R) / 2, y: H, "text-anchor": "middle" }, s).textContent = "Epoch";
  svg("line", { x1: L, x2: W - R, y1: y(top), y2: y(top), stroke: RED, "stroke-width": 2 }, s);
  svg("text", { x: W - R + 8, y: y(top) - 3, class: "val" }, s).textContent = `Trần ${num(top * 100, 1)}%`;
  svg("text", { x: W - R + 8, y: y(top) + 13 }, s).textContent = "do nhãn lệch";
  svg("path", { d: d.map((v, i) => `${i ? "L" : "M"}${x(i + 1)} ${y(v)}`).join(""), class: "trace", pathLength: 1 }, s);
  svg("circle", { cx: x(d.length), cy: y(d.at(-1)), r: 4.5, fill: MASK, class: "late" }, s);
  svg("text", { x: W - R + 8, y: y(d.at(-1)) + 8, class: "val late" }, s).textContent = `YOLO26m ${num(d.at(-1) * 100, 1)}%`;
  const dot = svg("circle", { r: 5, fill: MASK, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, s), tip = tooltip(host);
  s.onpointermove = (e) => {
    const b = s.getBoundingClientRect(), k = b.width / W, i = Math.max(0, Math.min(d.length - 1, Math.round((((e.clientX - b.left) / k - L) / (W - L - R)) * (d.length - 1))));
    dot.setAttribute("cx", x(i + 1)); dot.setAttribute("cy", y(d[i])); dot.setAttribute("visibility", "visible");
    tip.show(x(i + 1) * k, y(d[i]) * k, `Epoch ${i + 1}: recall ${num(d[i] * 100, 1)}%`);
  };
  s.onpointerleave = () => { dot.setAttribute("visibility", "hidden"); tip.hide(); };
}

/** Mỗi hàng là vài điểm trên cùng một trục 0..1, nối bằng một thanh. */
function dotRows(host, rows, keys, { label, left = 116, bold = [], from = 0 }) {
  const narrow = chartWidth(host) < 460, W = chartWidth(host), L = left, R = 20, wide = keys.map(([, n]) => n.length * 7.6 + 40);
  const lines = narrow ? keys.length : 1, T = 34 + lines * 22, step = 40, H = T + rows.length * step + 34, x = (v) => L + ((v - from) / (1 - from)) * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, host);
  let px = 8;
  keys.forEach(([color, name], i) => {
    const cx = narrow ? 8 : px, cy = narrow ? 12 + i * 22 : 12;
    svg("circle", { cx, cy, r: 6, fill: color }, s); svg("text", { x: cx + 12, y: cy + 5, class: "name" }, s).textContent = name;
    px += wide[i];
  });
  for (const v of from ? [0.5, 0.6, 0.7, 0.8, 0.9, 1] : [0, 0.25, 0.5, 0.75, 1]) {
    svg("line", { x1: x(v), x2: x(v), y1: T - 16, y2: H - 30, class: "grid" }, s);
    svg("text", { x: x(v), y: H - 10, "text-anchor": "middle" }, s).textContent = num(v, v % 0.25 || v % 0.5 === 0 ? 1 : 2);
  }
  const tip = tooltip(host);
  rows.forEach(([name, ...v], i) => {
    const y = T + i * step + 6, g = svg("g", { class: "dots", style: `--i:${i}` }, s), lo = Math.min(...v), hi = Math.max(...v);
    svg("rect", { x: 0, y: y - step / 2, width: W, height: step, fill: "transparent" }, g);
    const t = svg("text", { x: 0, y: y + 5, class: "name" }, g);
    t.textContent = name;
    if (bold.includes(i)) t.setAttribute("style", "font-weight:680");
    svg("line", { x1: x(lo), x2: x(hi), y1: y, y2: y, stroke: "#9aa6c6", "stroke-width": 3 }, g);
    v.forEach((p, k) => svg("circle", { cx: x(p), cy: y, r: 7, fill: keys[k][0], stroke: "#fff", "stroke-width": 2, class: "slide", style: `--from:${x(v[0]) - x(p)}px` }, g));
    if (bold.includes(i)) {
      svg("text", { x: x(lo) - 12, y: y + 5, "text-anchor": "end", class: "val" }, g).textContent = num(lo);
      svg("text", { x: x(hi) + 12, y: y + 5, class: "val" }, g).textContent = num(hi);
    }
    g.onpointerenter = () => { const k = s.getBoundingClientRect().width / W; tip.show((W / 2) * k, (y - 6) * k, `${name}: ${v.map((p) => num(p)).join(" → ")}`); };
    g.onpointerleave = () => tip.hide();
  });
}

/* ---------- Dòng ảnh: mỗi hạt là khoảng 12 ảnh ---------- */
function flow(results) {
  const canvas = $("flow"), g = canvas.getContext("2d"), wrong = results.audit.repair;
  const rate = (n) => wrong[n]?.wrong_ratio ?? 0;
  const left = [["693 ảnh chụp", "mười bo mạch"], ["1.500 ảnh quét", "đen trắng"]];
  const mid = [["HRIPCB-3", 1386, 0, rate("HRIPCB-3")], ["PKU_Dataset", 3326, 0, rate("PKU_Dataset")], ["PCB-Defect-Detection-2", 4877, 0, 0], ["DeepPCB-5", 6105, 1, 0]];
  const sum = mid.reduce((a, m) => a + m[1], 0), bad = mid.reduce((a, m) => a + m[1] * m[3], 0) / sum;
  let W, H, bands = [], dots = [], pads, lastT = 0;
  function layout() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    W = canvas.clientWidth; H = W < 600 ? 470 : 440;
    canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = `${H}px`; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const top = 30, gap = 34, use = H - top - 20 - gap * 3, x = W < 600 ? [0, W * 0.4, W - 10] : [0, W * 0.44, W - 12];
    pads = { left: [], mid: [], right: null };
    let y = top;
    for (const [name, n, src, r] of mid) { const h = (n / sum) * use; pads.mid.push({ name, n, r, src, x: x[1], y, h }); y += h + gap; }
    const s0 = pads.mid.slice(0, 3).reduce((a, m) => a + m.h, 0), s1 = pads.mid[3].h, k0 = 0.42;
    pads.left = [{ x: 0, y: top + 40, h: s0 * k0 }, { x: 0, y: pads.mid[3].y + s1 * 0.25, h: s1 * 0.5 }];
    pads.right = { x: x[2], y: (H - use) / 2, h: use };
    bands = [];
    let ry = pads.right.y;
    const ly = pads.left.map((p) => p.y);
    for (const m of pads.mid) {
      const lh = (m.h / (m.src ? s1 : s0)) * pads.left[m.src].h;
      bands.push({ m, a: { x: 12, y: ly[m.src], h: lh }, b: { x: m.x, y: m.y, h: m.h }, c: { x: x[2], y: ry, h: m.h } });
      ly[m.src] += lh; ry += m.h;
    }
    dots = [];
    for (const b of bands) for (let i = 0; i < b.m.n / 12; i++) dots.push({ b, t: Math.random() * 2, u: Math.random(), v: 0.16 + Math.random() * 0.05, bad: Math.random() < b.m.r });
  }
  const ease = (t) => t * t * (3 - 2 * t);
  const at = (p, q, t, u) => [p.x + (q.x - p.x) * t, (p.y + p.h * u) + (q.y + q.h * u - p.y - p.h * u) * ease(t)];
  function band(p, q) {
    const c = (p.x + q.x) / 2;
    g.beginPath(); g.moveTo(p.x, p.y); g.bezierCurveTo(c, p.y, c, q.y, q.x, q.y); g.lineTo(q.x, q.y + q.h); g.bezierCurveTo(c, q.y + q.h, c, p.y + p.h, p.x, p.y + p.h); g.fill();
  }
  function text(str, x, y, weight = 400, color = INK, size = 14) { g.font = `${weight} ${size}px Archivo, sans-serif`; g.lineWidth = 4; g.lineJoin = "round"; g.strokeStyle = "#fff"; g.strokeText(str, x, y); g.fillStyle = color; g.fillText(str, x, y); }
  function draw(now) {
    const dt = Math.min(0.05, (now - lastT) / 1000 || 0);
    lastT = now;
    g.clearRect(0, 0, W, H);
    g.fillStyle = "rgb(28 63 159 / .09)";
    for (const b of bands) { band(b.a, b.b); band(b.b, b.c); }
    const r = W < 600 ? 1.5 : 1.9;
    for (const d of dots) {
      d.t = (d.t + d.v * dt * 1.4) % 2;
      const [x, y] = d.t < 1 ? at(d.b.a, d.b.b, d.t, d.u) : at(d.b.b, d.b.c, d.t - 1, d.u);
      g.fillStyle = d.bad && d.t > 0.5 ? RED : d.b.m.src ? "#5b678d" : BLUE; // nhãn lệch từ lúc ảnh bị xoay để tạo bộ dữ liệu
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
    }
    g.fillStyle = MASK; g.fillRect(0, pads.left[0].y, 12, pads.left[0].h);
    g.fillStyle = INK; g.fillRect(0, pads.left[1].y, 12, pads.left[1].h);
    for (const m of pads.mid) { g.fillStyle = m.src ? INK : MASK; g.fillRect(m.x, m.y, 5, m.h); if (m.r) { g.fillStyle = RED; g.fillRect(m.x, m.y, 5, m.h * m.r); } }
    g.fillStyle = MASK; g.fillRect(pads.right.x, pads.right.y, 12, pads.right.h);
    g.fillStyle = RED; g.fillRect(pads.right.x, pads.right.y, 12, pads.right.h * bad);
    g.textAlign = "left";
    pads.left.forEach((p, i) => { text(left[i][0], 0, p.y - 24, 640); text(left[i][1], 0, p.y - 7, 400, "#535d7e"); });
    pads.mid.forEach((m) => {
      const small = W < 600, name = small && m.name.length > 14 ? "PCB-DD-2" : m.name;
      text(name, m.x, m.y - 8, 640, INK, small ? 13 : 14);
      const w = g.measureText(name).width;
      text(m.r ? `${int(m.n)} ảnh, ${Math.round(m.r * 100)}% lệch` : `${int(m.n)} ảnh`, m.x + w + 8, m.y - 8, 400, m.r ? RED : "#535d7e", small ? 12.5 : 14);
    });
    g.textAlign = "right";
    const y = W < 600 ? pads.right.y + pads.right.h + 40 : pads.right.y - 7; // màn hình hẹp: đặt xuống dưới cho khỏi đè nhãn PKU
    text("Bộ gộp của bài giữa kỳ", W, y - 17, 640, INK, W < 600 ? 13 : 14);
    text(`${int(sum)} ảnh, ${Math.round(bad * 100)}% lệch`, W, y, 400, RED, W < 600 ? 12.5 : 14);
  }
  layout();
  document.fonts.ready.then(() => draw(0));
  whileVisible(canvas, draw);
  return () => { layout(); draw(0); };
}

/* ---------- Bản đồ dữ liệu ---------- */
const PLACES = [["Ảnh cả bo", MASK], ["Ảnh cận cảnh", GREEN], ["Ảnh đen trắng", INK], ["Bo nền vàng", "#b07a08"]];
async function dataMap() {
  const [data, atlas] = await Promise.all([fetch("data/map.json").then((r) => r.json()), new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = "data/map.jpg"; })]);
  const canvas = $("map"), g = canvas.getContext("2d"), n = data.thumb, tip = $("map-tip");
  const nodes = data.points.map(([x, y, k], i) => ({ x, y, k, i, sx: 0, sy: 0 }));
  let W, H, side, start = 0, sorted = false, from = nodes.map(() => [0, 0]), raf = 0;
  const mixed = () => { // xếp thành lưới theo thứ tự ngẫu nhiên
    const cols = Math.ceil(Math.sqrt((nodes.length * W) / H)), rows = Math.ceil(nodes.length / cols), order = nodes.map((_, i) => i).sort(() => Math.random() - 0.5);
    order.forEach((i, j) => { nodes[i].gx = ((j % cols) + 0.5) / cols; nodes[i].gy = (Math.floor(j / cols) + 0.5) / rows; });
  };
  const spot = (v) => { const w = Math.min(W * 0.93, H * 1.75), h = H * 0.8; return sorted ? [(W - w) / 2 + v.x * w, (H - h) / 2 + v.y * h] : [v.gx * W, v.gy * H]; };
  function layout() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    W = canvas.clientWidth; H = Math.round(Math.min(560, Math.max(360, W * 0.62))); side = W < 600 ? 15 : 24;
    canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = `${H}px`; g.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function draw(now) {
    g.clearRect(0, 0, W, H);
    let moving = false;
    for (const v of nodes) {
      const t = calm.matches || !start ? 1 : Math.min(1, Math.max(0, (now - start - v.k * 110 - (v.i % 50) * 7) / 1100)), e = 1 - (1 - t) ** 4, [tx, ty] = spot(v);
      if (t < 1) moving = true;
      v.sx = from[v.i][0] + (tx - from[v.i][0]) * e; v.sy = from[v.i][1] + (ty - from[v.i][1]) * e;
      g.fillStyle = PLACES[v.k][1];
      g.fillRect(v.sx - side / 2 - 1.5, v.sy - side / 2 - 1.5, side + 3, side + 3);
      g.drawImage(atlas, (v.i % data.columns) * n, Math.floor(v.i / data.columns) * n, n, n, v.sx - side / 2, v.sy - side / 2, side, side);
    }
    if (sorted && !moving) {
      g.font = "660 15px Archivo, sans-serif"; g.textAlign = "center";
      PLACES.forEach(([name, color], k) => {
        const own = nodes.filter((v) => v.k === k), top = Math.min(...own.map((v) => v.sy)), low = Math.max(...own.map((v) => v.sy)), mid = own.reduce((a, v) => a + v.sx, 0) / own.length;
        const y = top > 22 ? top - side / 2 - 9 : low + side / 2 + 21, half = g.measureText(name).width / 2 + 4, cx = Math.max(half, Math.min(W - half, mid));
        g.lineWidth = 5; g.strokeStyle = "#fff"; g.strokeText(name, cx, y); g.fillStyle = color; g.fillText(name, cx, y);
      });
    }
    raf = moving ? requestAnimationFrame(draw) : 0;
  }
  function go(state) {
    from = nodes.map((v) => [v.sx, v.sy]); sorted = state; start = performance.now();
    $("map-go").textContent = sorted ? "Trộn lại" : "Để mô hình xếp chỗ";
    if (!raf) raf = requestAnimationFrame(draw);
  }
  layout(); mixed(); draw(0);
  $("map-go").onclick = () => { if (sorted) mixed(); go(!sorted); };
  new IntersectionObserver(([e], o) => { if (e.isIntersecting) { o.disconnect(); if (!sorted) go(true); } }, { threshold: 0.55 }).observe(canvas);
  canvas.onpointermove = (e) => {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, d = side;
    for (const v of nodes) { const q = Math.hypot(v.sx - x, v.sy - y); if (q < d) { d = q; best = v; } }
    tip.hidden = !best;
    if (!best) return;
    tip.style.left = `${Math.max(56, Math.min(W - 56, best.sx))}px`; tip.style.top = `${best.sy}px`;
    tip.classList.toggle("below", best.sy < 150);
    const c = tip.querySelector("canvas").getContext("2d");
    c.drawImage(atlas, (best.i % data.columns) * n, Math.floor(best.i / data.columns) * n, n, n, 0, 0, 96, 96);
    tip.querySelector("span").textContent = PLACES[best.k][0];
  };
  canvas.onpointerleave = () => { tip.hidden = true; };
  return () => { layout(); start = 0; if (!sorted) mixed(); draw(0); };
}

/* ---------- Bảng chấm chéo ---------- */
function matrix(results) {
  const cols = [["boards", "Ảnh cả bo"], ["tiles", "Ảnh cận cảnh"], ["deeppcb", "Ảnh đen trắng"], ["external", "Bo nền vàng"]];
  const rows = ["boards", "tiles", "deeppcb", "merged", "adapted", "final"];
  const mix = (v) => { const a = [233, 237, 247], b = [20, 46, 120], t = Math.min(1, Math.max(0, v)); return `rgb(${a.map((p, i) => Math.round(p + (b[i] - p) * t)).join(" ")})`; };
  const table = $("matrix");
  table.innerHTML = `<thead><tr><th scope="col">Học từ</th>${cols.map(([, n]) => `<th scope="col">${n}</th>`).join("")}</tr></thead><tbody>${rows
    .map((m, i) => `<tr><th scope="row">${MODELS[m]}</th>${cols.map(([t], j) => { const v = results.cross[m][t].ap50; return `<td><button type="button" data-m="${m}" data-t="${t}" style="--i:${i + j};background:${mix(v)};color:${v > 0.45 ? "#fff" : INK}">${num(v)}</button></td>`; }).join("")}</tr>`).join("")}</tbody>`;
  const all = [...table.querySelectorAll("button")];
  const read = (b) => {
    all.forEach((o) => o.setAttribute("aria-pressed", o === b));
    const { m, t } = b.dataset, r = results.cross[m][t], col = cols.find((c) => c[0] === t)[1].toLowerCase(), name = MODELS[m];
    $("reading").textContent = `Mô hình học từ ${name[0].toLowerCase()}${name.slice(1)}, chấm trên ${int(r.images)} ảnh loại “${col}”: mAP@50 ${num(r.ap50)}. Ở ngưỡng ${m === "final" ? "mặc định" : "25%"}, mô hình tìm được ${Math.round(r.recall * 100)}% số lỗi và ${Math.round(r.precision * 100)}% cảnh báo là đúng.`;
  };
  all.forEach((b) => { b.onclick = () => read(b); });
  read(all.find((b) => b.dataset.m === "merged" && b.dataset.t === "external"));
}

export function setup(results) {
  const o = results.ablation.original, f = results.ablation.repaired;
  const charts = () => {
    ceilingChart(results);
    dotRows($("ablation"), [["Trung bình", o.ap50, f.ap50], ...CLASSES.map((c, i) => [VI[i], o.classes[c].ap50, f.classes[c].ap50])],
      [[RED, "Học nhãn gốc"], [BLUE, "Học nhãn đã sửa"]], { label: `mAP@50 trung bình: học nhãn gốc ${num(o.ap50)}, học nhãn đã sửa ${num(f.ap50)}`, bold: [0] });
    const c = results.cross, names = { boards: "Ảnh cả bo", tiles: "Ảnh cận cảnh", deeppcb: "Ảnh đen trắng", external: "Bo nền vàng" };
    dotRows($("steps"), Object.entries(names).map(([d, n]) => [n, c.adapted[d].ap50, c.final[d].ap50, results.careful[d].ap50]),
      [["#9aa6c6", "Bản trước"], [BLUE, "Bản cuối"], [GOLD, "Bản cuối, soi kỹ"]], { label: "mAP@50 của bản trước, bản cuối và bản cuối ở chế độ soi kỹ, trên bốn loại ảnh", bold: [0, 1, 2, 3], from: 0.5 });
  };
  charts(); matrix(results);
  // biểu đồ chỉ chạy hiệu ứng một lần, khi cuộn tới
  const io = new IntersectionObserver((list) => list.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("seen"); io.unobserve(e.target); } }), { threshold: 0.35 });
  ["ceiling", "ablation", "steps", "matrix"].forEach((id) => io.observe($(id)));
  const redraw = [charts, flow(results)];
  dataMap().then((r) => redraw.push(r)).catch((e) => { console.error(e); $("map").closest("section").hidden = true; });
  let last = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== last) { last = innerWidth; redraw.forEach((r) => r()); } });
}
