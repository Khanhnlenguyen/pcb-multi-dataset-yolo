import { targetSize, compare, CLASSES } from "./detector.mjs";

const $ = (id) => document.getElementById(id);
const VI = ["Thiếu lỗ", "Mẻ cạnh mạch", "Đứt mạch", "Chập mạch", "Gai đồng", "Đồng dư"];
const MODELS = {
  adapted: { name: "Cả ba loại, thêm bo nền vàng", short: "Cả ba loại, thêm bo nền vàng" },
  merged: { name: "Cả ba loại ảnh", short: "Cả ba loại ảnh" },
  boards: { name: "Ảnh chụp cả bo", short: "Ảnh cả bo" },
  tiles: { name: "Ảnh cận cảnh", short: "Ảnh cận cảnh" },
  deeppcb: { name: "Ảnh quét đen trắng", short: "Ảnh đen trắng" },
};
const num = (v, d = 2) => v.toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const svg = (tag, attrs = {}, parent) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  parent?.append(el);
  return el;
};

const [samples, results] = await Promise.all(["samples", "results"].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));

/* ---------- Mở đầu: đưa khung nhãn về đúng chỗ ---------- */
{
  const hero = $("hero"), board = $("board"), zooms = $("zooms"), button = $("fix"), key = $("board-key");
  const ZOOM = 9; // bo mạch được phóng gấp bao nhiêu lần bề rộng một ô phóng to
  let current = 0, fixed = false, marks = [], cells = [];

  const place = () => {
    const s = samples.repair[current];
    const at = fixed ? s.after : s.before;
    at.forEach((b, i) => {
      const a = s.after[i];
      const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2;
      marks[i].style.transform = `translate(${(cx - (a.x1 + a.x2) / 2) * 100}px, ${(cy - (a.y1 + a.y2) / 2) * 100}px)`;
      const pos = (c) => `${((c * ZOOM - 0.5) / (ZOOM - 1)) * 100}%`;
      cells[i].style.backgroundPosition = `${pos(cx)} ${pos(cy)}`;
    });
    hero.classList.toggle("fixed", fixed);
    button.textContent = fixed ? "Xem lại nhãn gốc" : "Sửa nhãn";
    button.setAttribute("aria-pressed", fixed);
    $("verdict").textContent = fixed
      ? "Năm khung giờ nằm đúng tâm năm lỗi."
      : `Năm khung nhãn gốc, phóng to. Khung lệch khoảng ${Math.round(s.shift)} pixel, trên ảnh rộng 640 pixel.`;
  };
  const show = (i) => {
    current = i; fixed = false;
    const s = samples.repair[i];
    board.innerHTML = `<img src="samples/${s.id}.jpg" alt="Bo mạch bị xoay, có năm khung nhãn" width="640" height="640">`;
    const layer = svg("svg", { viewBox: "0 0 100 100", "aria-hidden": "true" }, board);
    marks = s.after.map((a) => {
      const g = svg("g", {}, layer);
      const r = { x: a.x1 * 100 - 0.8, y: a.y1 * 100 - 0.8, width: (a.x2 - a.x1) * 100 + 1.6, height: (a.y2 - a.y1) * 100 + 1.6 };
      svg("rect", { ...r, class: "halo" }, g); svg("rect", { ...r, class: "edge" }, g);
      return g;
    });
    zooms.innerHTML = "";
    const verdict = document.createElement("p");
    verdict.className = "verdict small"; verdict.id = "verdict"; verdict.setAttribute("role", "status");
    cells = s.after.map(() => {
      const d = document.createElement("div");
      d.setAttribute("aria-hidden", "true");
      d.className = "zoom";
      d.style.backgroundImage = `url(samples/${s.id}.jpg)`;
      d.style.backgroundSize = `${ZOOM * 100}%`;
      return zooms.appendChild(d);
    });
    zooms.append(verdict);
    [...key.children].forEach((b, j) => b.setAttribute("aria-pressed", j === i));
    place();
  };
  samples.repair.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<img src="samples/${s.id}.jpg" alt="Bo mạch ${i + 1}" width="64" height="64">`;
    b.onclick = () => show(i);
    key.append(b);
  });
  button.onclick = () => { fixed = !fixed; place(); };
  show(0);
}

/* ---------- Phòng thử ---------- */
const worker = new Worker("worker.mjs", { type: "module" });
const waiting = new Map();
let seq = 0;
worker.onmessage = ({ data }) => {
  const job = waiting.get(data.id);
  if (!job) return;
  if (data.type === "done") { waiting.delete(data.id); job.resolve(data); }
  else if (data.type === "error") { waiting.delete(data.id); job.reject(new Error(data.message)); }
  else job.progress?.(data);
};
const FLOOR = 0.05; // quét một lần ở ngưỡng thấp, thanh trượt chỉ lọc lại

function pixels(img, mode) {
  const [w, h] = targetSize(img.naturalWidth, img.naturalHeight, mode);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, w, h);
  return { rgba: g.getImageData(0, 0, w, h).data, width: w, height: h };
}
function run(model, img, mode, progress) {
  const id = ++seq;
  const p = pixels(img, mode);
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject, progress });
    worker.postMessage({ id, model, conf: FLOOR, ...p }, [p.rgba.buffer]);
  });
}

const lab = { sample: null, img: null, model: "adapted", conf: 0.25, found: null, turn: 0 };

function overlay(host, img, items, missed) {
  host.querySelector("svg")?.remove();
  const W = img.naturalWidth, H = img.naturalHeight;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }, host);
  const pad = Math.max(W, H) * 0.005;
  const rect = (b, cls) => {
    const r = { x: b.x1 * W - pad, y: b.y1 * H - pad, width: (b.x2 - b.x1) * W + 2 * pad, height: (b.y2 - b.y1) * H + 2 * pad };
    svg("rect", { ...r, class: "halo" }, s);
    const e = svg("rect", { ...r, class: cls }, s);
    svg("title", {}, e).textContent = VI[b.cls];
  };
  missed.forEach((b) => rect(b, "mark-miss"));
  items.forEach((b) => rect(b, b.correct === false ? "mark-bad" : "mark-good"));
}

function judge(found, sample, img, conf) {
  const kept = found.filter((b) => b.score >= conf);
  if (!sample.truth) return { items: kept, missed: [], hits: null };
  const r = compare(kept, sample.truth, [img.naturalWidth, img.naturalHeight]);
  return { items: r.marked, missed: r.missed, hits: r.hits };
}

function paint() {
  if (!lab.found) return;
  const { items, missed, hits } = judge(lab.found, lab.sample, lab.img, lab.conf);
  overlay($("shot"), lab.img, items, missed);
  const wrong = items.filter((b) => b.correct === false).length;
  if (hits === null) {
    $("answer").textContent = items.length ? `Tìm thấy ${items.length} chỗ nghi có lỗi` : "Không thấy lỗi nào ở ngưỡng này";
    $("detail").textContent = items.length ? "Ảnh của bạn không có nhãn thật để đối chiếu." : "Thử kéo ngưỡng tin cậy xuống, hoặc đổi cách chụp ở bên dưới.";
  } else {
    $("answer").textContent = `Tìm được ${hits} trên ${lab.sample.truth.length} lỗi`;
    $("detail").textContent = wrong ? `Báo nhầm ${wrong} chỗ.` : "Không báo nhầm chỗ nào.";
  }
  $("legend").hidden = hits === null;
  const count = CLASSES.map((_, c) => items.filter((b) => b.cls === c).length);
  $("tally").innerHTML = count.map((n, c) => (n ? `<li><span>${VI[c]}</span><b>${n}</b></li>` : "")).join("");
}

const busy = (text, p) => {
  $("busy").hidden = text === null;
  if (text !== null) { $("busy-text").textContent = text; $("busy-bar").value = p; }
};
const phase = (m) => (m.type === "load" ? busy(`Đang tải mô hình, ${Math.round(m.p * 100)}%`, m.p) : busy("Đang quét ảnh", m.p));

async function scan() {
  const turn = ++lab.turn;
  lab.found = null;
  $("shot").querySelector("svg")?.remove();
  $("answer").textContent = "Đang soi";
  $("detail").textContent = "";
  $("tally").innerHTML = "";
  busy("Đang chuẩn bị mô hình", 0);
  try {
    const r = await run(lab.model, lab.img, lab.sample.mode, (m) => turn === lab.turn && phase(m));
    if (turn !== lab.turn) return;
    lab.found = r.found;
    busy(null);
    paint();
  } catch (e) {
    if (turn !== lab.turn) return;
    busy(null);
    $("answer").textContent = "Chưa soi được ảnh này";
    console.error(e);
    $("detail").textContent = "Không tải được mô hình. Kiểm tra kết nối mạng rồi chọn lại ảnh.";
  }
}

async function open(sample, src) {
  $("four").hidden = true;
  const img = new Image();
  img.src = src;
  img.alt = sample.title;
  try { await img.decode(); } catch {
    $("answer").textContent = "Không mở được tệp này";
    $("detail").textContent = "Hãy chọn ảnh JPG, PNG hoặc WebP.";
    return;
  }
  lab.sample = sample; lab.img = img;
  $("shot").replaceChildren(img);
  $("mode-field").hidden = Boolean(sample.truth);
  document.querySelectorAll("#strip button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === sample.id));
  return scan();
}

samples.lab.forEach((s) => {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.id = s.id; b.title = s.title;
  b.innerHTML = `<img src="samples/${s.id}.jpg" alt="${s.title}" loading="lazy">`;
  b.onclick = () => open(s, `samples/${s.id}.jpg`);
  $("strip").append(b);
});
const upload = (file) => file && open({ id: "upload", title: "Ảnh của bạn", mode: $("mode").value }, URL.createObjectURL(file));
$("file").onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
const stage = $("stage");
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("drop"); };
stage.ondragleave = () => stage.classList.remove("drop");
stage.ondrop = (e) => { e.preventDefault(); stage.classList.remove("drop"); upload(e.dataTransfer.files[0]); };
$("mode").onchange = () => { lab.sample.mode = $("mode").value; $("four").hidden = true; scan(); };

for (const [id, m] of Object.entries(MODELS)) {
  const l = document.createElement("label");
  l.innerHTML = `<input type="radio" name="model" value="${id}" ${id === "adapted" ? "checked" : ""}><span>${m.name}</span>`;
  l.firstChild.onchange = () => { lab.model = id; scan(); };
  $("models").append(l);
}
$("conf").oninput = (e) => { lab.conf = e.target.value / 100; $("conf-out").textContent = `${e.target.value}%`; paint(); if (!$("four").hidden) drawFour(); };

let four = [];
function drawFour() {
  four.forEach(({ found, shot, note, img, sample }) => {
    const { items, missed, hits } = judge(found, sample, img, lab.conf);
    overlay(shot, img, items, missed);
    const wrong = items.filter((b) => b.correct === false).length;
    note.textContent = hits === null ? `Tìm thấy ${items.length} chỗ` : `Đúng ${hits} trên ${sample.truth.length}, báo nhầm ${wrong}`;
  });
}
$("compare").onclick = async () => {
  if (!lab.img) return;
  const { img, sample } = lab, box = $("four");
  $("compare").disabled = true;
  box.innerHTML = ""; four = [];
  box.hidden = false;
  try {
    for (const [id, m] of Object.entries(MODELS)) {
      const f = document.createElement("figure"), shot = document.createElement("div"), cap = document.createElement("figcaption");
      const pic = img.cloneNode(), note = document.createElement("span");
      shot.className = "shot"; shot.append(pic);
      cap.innerHTML = `<b>Học từ: ${m.short.toLowerCase()}</b>`;
      note.textContent = "Đang soi"; cap.append(note); f.append(shot, cap); box.append(f);
      const r = await run(id, img, sample.mode, (p) => { note.textContent = p.type === "load" ? `Đang tải mô hình, ${Math.round(p.p * 100)}%` : `Đang quét, ${Math.round(p.p * 100)}%`; });
      four.push({ found: r.found, shot, note, img, sample });
      drawFour();
    }
  } catch (e) {
    console.error(e);
    box.insertAdjacentHTML("beforeend", "<p>Không tải được mô hình. Kiểm tra kết nối mạng rồi bấm lại.</p>");
  }
  $("compare").disabled = false;
};

// Mở một bo nền vàng rồi chạy cả năm mô hình trên đó
$("see-new").onclick = async () => {
  const s = samples.lab.find((v) => v.id === "ngoai-1");
  $("thu").scrollIntoView();
  await open(s, `samples/${s.id}.jpg`);
  $("compare").click();
};

$("save").onclick = () => {
  if (!lab.found) return;
  const { items, missed } = judge(lab.found, lab.sample, lab.img, lab.conf);
  const W = lab.img.naturalWidth, H = lab.img.naturalHeight;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d"), lw = Math.max(2, Math.max(W, H) / 320), pad = Math.max(W, H) * 0.005;
  g.drawImage(lab.img, 0, 0);
  g.font = `600 ${Math.max(12, Math.max(W, H) / 48)}px Archivo, sans-serif`;
  const rect = (b, color, dash) => {
    const r = [b.x1 * W - pad, b.y1 * H - pad, (b.x2 - b.x1) * W + 2 * pad, (b.y2 - b.y1) * H + 2 * pad];
    g.setLineDash([]); g.strokeStyle = "#fff"; g.lineWidth = lw * 2.2; g.strokeRect(...r);
    g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = lw; g.strokeRect(...r);
    g.setLineDash([]); g.lineWidth = lw * 1.8; g.strokeStyle = "#fff"; g.strokeText(VI[b.cls], r[0], r[1] - lw * 2);
    g.fillStyle = color; g.fillText(VI[b.cls], r[0], r[1] - lw * 2);
  };
  missed.forEach((b) => rect(b, "#000", [lw * 3, lw * 2]));
  items.forEach((b) => rect(b, b.correct === false ? "#d92b26" : "#1f54e0", []));
  c.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ket-qua-${lab.sample.id}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
};

/* ---------- Biểu đồ ---------- */
// Vẽ theo bề rộng thật của khung chứa, để chữ không bị thu nhỏ trên điện thoại.
const chartWidth = (host) => { host.innerHTML = ""; return Math.max(320, Math.min(680, Math.round(host.clientWidth))); };

function tooltip(host) {
  const t = document.createElement("div");
  t.className = "tip";
  host.append(t);
  return {
    show(x, y, html) { t.innerHTML = html; t.style.left = `${x}px`; t.style.top = `${y}px`; t.classList.add("on"); },
    hide() { t.classList.remove("on"); },
  };
}

function ceilingChart() {
  const host = $("ceiling"), d = results.midterm.recall_by_epoch, top = results.midterm.ceiling;
  const W = chartWidth(host), H = Math.round(W * 0.3) + 160, L = 44, R = 118, T = 18, B = 40, y0 = 0.55, y1 = 0.8;
  const x = (e) => L + ((e - 1) / (d.length - 1)) * (W - L - R), y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Recall của YOLO26m tăng từ ${num(d[0] * 100, 1)}% lên ${num(d.at(-1) * 100, 1)}% sau ${d.length} epoch, gần chạm trần ${num(top * 100, 1)}%` }, host);
  for (const v of [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]) {
    svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }, s);
    svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, s).textContent = `${Math.round(v * 100)}%`;
  }
  for (const e of [1, 10, 20, 30, 40, 55]) svg("text", { x: x(e), y: H - 16, "text-anchor": "middle" }, s).textContent = e;
  svg("text", { x: (L + W - R) / 2, y: H - 0, "text-anchor": "middle" }, s).textContent = "Epoch";
  svg("line", { x1: L, x2: W - R, y1: y(top), y2: y(top), stroke: "#d92b26", "stroke-width": 2 }, s);
  const a = svg("text", { x: W - R + 8, y: y(top) - 3, class: "val" }, s); a.textContent = `Trần ${num(top * 100, 1)}%`;
  svg("text", { x: W - R + 8, y: y(top) + 13 }, s).textContent = "do nhãn lệch";
  svg("path", { d: d.map((v, i) => `${i ? "L" : "M"}${x(i + 1)} ${y(v)}`).join(""), fill: "none", stroke: "#1c3f9f", "stroke-width": 2.4, "stroke-linejoin": "round" }, s);
  svg("circle", { cx: x(d.length), cy: y(d.at(-1)), r: 4.5, fill: "#1c3f9f" }, s);
  svg("text", { x: W - R + 8, y: y(d.at(-1)) + 8, class: "val" }, s).textContent = `YOLO26m ${num(d.at(-1) * 100, 1)}%`;
  const dot = svg("circle", { r: 5, fill: "#1c3f9f", stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, s);
  const tip = tooltip(host);
  s.onpointermove = (e) => {
    const b = s.getBoundingClientRect(), k = b.width / W;
    const i = Math.max(0, Math.min(d.length - 1, Math.round((((e.clientX - b.left) / k - L) / (W - L - R)) * (d.length - 1))));
    dot.setAttribute("cx", x(i + 1)); dot.setAttribute("cy", y(d[i])); dot.setAttribute("visibility", "visible");
    tip.show(x(i + 1) * k, y(d[i]) * k, `Epoch ${i + 1}: recall ${num(d[i] * 100, 1)}%`);
  };
  s.onpointerleave = () => { dot.setAttribute("visibility", "hidden"); tip.hide(); };
}

function ablationChart() {
  const host = $("ablation"), before = results.ablation.original, after = results.ablation.repaired;
  const rows = [["Trung bình", before.ap50, after.ap50], ...CLASSES.map((c, i) => [VI[i], before.classes[c].ap50, after.classes[c].ap50])];
  const W = chartWidth(host), L = 116, R = 20, T = 52, step = 38, H = T + rows.length * step + 34;
  const x = (v) => L + v * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `mAP@50 trung bình: học nhãn gốc ${num(before.ap50)}, học nhãn đã sửa ${num(after.ap50)}` }, host);
  const key = (px, color, label) => { svg("circle", { cx: px, cy: 14, r: 6, fill: color }, s); svg("text", { x: px + 12, y: 19, class: "name" }, s).textContent = label; };
  key(8, "#d92b26", "Học nhãn gốc"); key(140, "#1f54e0", "Học nhãn đã sửa");
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg("line", { x1: x(v), x2: x(v), y1: T - 14, y2: H - 30, class: "grid" }, s);
    svg("text", { x: x(v), y: H - 10, "text-anchor": "middle" }, s).textContent = num(v, v % 0.5 ? 2 : 1);
  }
  const tip = tooltip(host);
  rows.forEach(([name, a, b], i) => {
    const y = T + i * step + 8, g = svg("g", {}, s);
    const t = svg("text", { x: 0, y: y + 5, class: "name" }, g); t.textContent = name;
    if (i === 0) t.setAttribute("style", "font-weight:680");
    svg("rect", { x: 0, y: y - step / 2, width: W, height: step, fill: "transparent" }, g);
    svg("line", { x1: x(a), x2: x(b), y1: y, y2: y, stroke: "#9aa6c6", "stroke-width": 3 }, g);
    svg("circle", { cx: x(a), cy: y, r: 7, fill: "#d92b26", stroke: "#fff", "stroke-width": 2 }, g);
    svg("circle", { cx: x(b), cy: y, r: 7, fill: "#1f54e0", stroke: "#fff", "stroke-width": 2 }, g);
    if (i === 0) {
      svg("text", { x: x(Math.min(a, b)) - 12, y: y + 5, "text-anchor": "end", class: "val" }, g).textContent = num(Math.min(a, b));
      svg("text", { x: x(Math.max(a, b)) + 12, y: y + 5, class: "val" }, g).textContent = num(Math.max(a, b));
    }
    g.onpointerenter = () => { const k = s.getBoundingClientRect().width / W; tip.show((W / 2) * k, (y - 6) * k, `${name}: ${num(a)} với nhãn gốc, ${num(b)} với nhãn đã sửa`); };
    g.onpointerleave = () => tip.hide();
  });
}

function matrix() {
  const cols = [["boards", "Ảnh cả bo"], ["tiles", "Ảnh cận cảnh"], ["deeppcb", "Ảnh đen trắng"], ["external", "Bo nền vàng"]];
  const rows = ["boards", "tiles", "deeppcb", "merged", "adapted"];
  const mix = (v) => { // một sắc xanh, nhạt đến đậm
    const a = [255, 255, 255], b = [20, 46, 120], t = Math.min(1, Math.max(0, v));
    return `rgb(${a.map((p, i) => Math.round(p + (b[i] - p) * t)).join(" ")})`;
  };
  const cell = (m, t) => results.cross[m][t];
  $("matrix").innerHTML = `<thead><tr><th scope="col">Học từ</th>${cols.map(([, n]) => `<th scope="col">${n}</th>`).join("")}</tr></thead><tbody>${rows
    .map((m) => `<tr><th scope="row">${MODELS[m].name}</th>${cols.map(([t]) => { const v = cell(m, t).ap50; return `<td><button type="button" data-m="${m}" data-t="${t}" style="background:${mix(v)};color:${v > 0.45 ? "#fff" : "#131d3d"}">${num(v)}</button></td>`; }).join("")}</tr>`).join("")}</tbody>`;
  const read = (b) => {
    document.querySelectorAll("#matrix button").forEach((o) => o.setAttribute("aria-pressed", o === b));
    const { m, t } = b.dataset, r = cell(m, t), col = cols.find((c) => c[0] === t)[1].toLowerCase();
    $("reading").textContent = `Mô hình học từ ${MODELS[m].name.toLowerCase()}, chấm trên ${r.images.toLocaleString("vi-VN")} ảnh loại “${col}”: mAP@50 ${num(r.ap50)}. Ở ngưỡng 25%, mô hình tìm được ${Math.round(r.recall * 100)}% số lỗi và ${Math.round(r.precision * 100)}% cảnh báo là đúng.`;
  };
  document.querySelectorAll("#matrix button").forEach((b) => { b.onclick = () => read(b); });
  read(document.querySelector('#matrix button[data-m="merged"][data-t="external"]'));
}

const drawCharts = () => { ceilingChart(); ablationChart(); };
let lastWidth = innerWidth;
addEventListener("resize", () => { if (innerWidth !== lastWidth) { lastWidth = innerWidth; drawCharts(); } });
drawCharts(); matrix();
open(samples.lab[0], `samples/${samples.lab[0].id}.jpg`);
