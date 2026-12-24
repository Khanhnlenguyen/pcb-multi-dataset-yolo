// Chế độ "Soi một ảnh": quét, phóng tới từng lỗi, giải thích, so các mô hình, in phiếu kiểm tra.
import { $, ABOUT, MODELS, VI, calm, crop, csv, detectIn, el, int, judge, num, overlay, picture, save, svg } from "./ui.mjs";

const lab = { sample: null, img: null, model: "final", conf: 0.5, found: null, turn: 0, focus: -1, marks: [] };
const shot = $("shot"), stage = $("stage");
export const lastRun = () => lab;

const busy = (text, p = 0) => {
  $("busy").hidden = text === null;
  if (text !== null) { $("busy-text").textContent = text; $("busy-bar").value = p; }
};

/** Đèn soi: ảnh tối đi, ô nào quét xong thì sáng lên. */
function scanner(img) {
  const W = img.naturalWidth, H = img.naturalHeight;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "scan", "aria-hidden": "true" }, shot);
  const mask = svg("mask", { id: "lit" }, svg("defs", {}, s));
  svg("rect", { width: W, height: H, fill: "#fff" }, mask);
  svg("rect", { width: W, height: H, fill: "#0b1430", opacity: 0.62, mask: "url(#lit)" }, s);
  const sparks = svg("g", {}, s), lens = svg("rect", { class: "lens" }, s);
  return {
    step({ at, seen }) {
      const r = { x: at.x1 * W, y: at.y1 * H, width: (at.x2 - at.x1) * W, height: (at.y2 - at.y1) * H };
      svg("rect", { ...r, fill: "#000" }, mask);
      for (const [k, v] of Object.entries(r)) lens.setAttribute(k, v);
      seen.filter((b) => b.score > 0.4).forEach((b) => svg("circle", { class: "spark", cx: ((b.x1 + b.x2) / 2) * W, cy: ((b.y1 + b.y2) / 2) * H, r: Math.max(W, H) * 0.012 }, sparks));
    },
    end: () => s.remove(),
  };
}

/** Phóng ảnh tới lỗi thứ i trong danh sách; -1 là trở về cả bo. */
function focus(i) {
  lab.focus = i;
  const b = lab.marks[i];
  document.querySelectorAll("#findings button").forEach((k, j) => k.setAttribute("aria-pressed", j === i));
  $("whole").hidden = !b;
  $("about").hidden = !b;
  if (!b) { shot.style.transform = ""; shot.style.setProperty("--z", 1); return; }
  const side = Math.max((b.x2 - b.x1) * shot.clientWidth, (b.y2 - b.y1) * shot.clientHeight);
  const z = Math.max(1.4, Math.min(7, (0.24 * Math.min(stage.clientWidth, stage.clientHeight)) / side));
  const cx = ((b.x1 + b.x2) / 2) * shot.clientWidth, cy = ((b.y1 + b.y2) / 2) * shot.clientHeight;
  const hold = (c, full, view, off) => { // giữ ảnh phủ kín khung nhìn khi lỗi nằm sát mép
    const want = view / 2 - c * z, min = view - full * z;
    return (full * z <= view ? (view - full * z) / 2 : Math.min(0, Math.max(min, want))) - off;
  };
  const dx = hold(cx, shot.clientWidth, stage.clientWidth, shot.offsetLeft), dy = hold(cy, shot.clientHeight, stage.clientHeight, shot.offsetTop);
  shot.style.setProperty("--z", z);
  shot.style.transform = `translate(${dx}px, ${dy}px) scale(${z})`;
  const [what, why, harm] = ABOUT[b.cls];
  $("about").replaceChildren(el("h3", {}, VI[b.cls]), el("p", {}, what), el("p", {}, el("b", {}, "Thường do: "), why), el("p", {}, el("b", {}, "Hậu quả: "), harm));
}

function paint(animate = false) {
  if (!lab.found) return;
  const { items, missed, hits, wrong } = judge(lab.found, lab.sample.truth, lab.img, lab.conf);
  const pick = (i) => () => { focus(lab.focus === i ? -1 : i); };
  lab.marks = [...items, ...missed.map((b) => ({ ...b, lost: true }))]
    .map((b, i) => ({ ...b, kind: b.lost ? "miss" : b.correct === false ? "bad" : "good", title: VI[b.cls], onclick: pick(i) }));
  overlay(shot, lab.img, lab.marks, animate);
  if (hits === null) {
    $("answer").textContent = items.length ? `Tìm thấy ${items.length} chỗ nghi có lỗi` : "Không thấy lỗi nào ở ngưỡng này";
    $("detail").textContent = items.length ? "Bấm vào từng dòng để phóng tới chỗ đó." : "Thử hạ ngưỡng, bật Soi kỹ, hoặc đổi cách chụp ở bên dưới.";
  } else {
    $("answer").textContent = lab.sample.truth.length ? `Tìm được ${hits} trên ${lab.sample.truth.length} lỗi` : wrong ? `Báo nhầm ${wrong} chỗ trên bo lành` : "Bo lành, không báo nhầm";
    $("detail").textContent = !lab.marks.length ? "" : `${wrong ? `Báo nhầm ${wrong} chỗ.` : "Không báo nhầm chỗ nào."} Bấm vào từng dòng để phóng tới chỗ đó.`;
  }
  $("legend").hidden = hits === null;
  $("findings").replaceChildren(...lab.marks.map((b, i) => {
    const note = b.lost ? "Mô hình bỏ sót" : `Tin cậy ${Math.round(b.score * 100)}%${b.correct === false ? ", báo nhầm" : ""}`;
    return el("li", {}, el("button", { type: "button", onclick: pick(i), className: b.kind }, crop(lab.img, b), el("span", {}, el("b", {}, VI[b.cls]), note)));
  }));
  focus(-1);
}

async function scan() {
  const turn = ++lab.turn;
  lab.found = null; lab.marks = [];
  focus(-1);
  shot.querySelectorAll("svg").forEach((s) => s.remove());
  $("answer").textContent = "Đang soi"; $("detail").textContent = ""; $("findings").replaceChildren();
  busy("Đang chuẩn bị mô hình");
  const beam = scanner(lab.img);
  try {
    const r = await detectIn(lab.img, {
      model: lab.model, mode: lab.sample.mode, careful: $("careful").checked,
      progress: (m) => {
        if (turn !== lab.turn) return;
        if (m.type === "load") busy(`Đang tải mô hình, ${Math.round(m.p * 100)}%`, m.p); else { busy("Đang quét từng ô", m.p); beam.step(m); }
      },
    });
    if (turn !== lab.turn) return;
    lab.found = r.found; lab.ms = r.ms;
    busy(null); beam.end(); paint(true);
  } catch (e) {
    if (turn !== lab.turn) return;
    console.error(e);
    busy(null); beam.end();
    $("answer").textContent = "Chưa soi được ảnh này";
    $("detail").textContent = "Không tải được mô hình. Kiểm tra kết nối mạng rồi chọn lại ảnh.";
  }
}

export async function openSample(sample, src) {
  closeCamera();
  $("four").hidden = true;
  let img;
  try { img = await picture(src, sample.title); } catch {
    $("answer").textContent = "Không mở được tệp này"; $("detail").textContent = "Hãy chọn ảnh JPG, PNG hoặc WebP.";
    return;
  }
  lab.sample = sample; lab.img = img;
  shot.replaceChildren(img);
  $("mode-field").hidden = Boolean(sample.truth);
  if (!sample.truth) $("mode").value = sample.mode;
  document.querySelectorAll("#strip button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === sample.id));
  await scan();
}
export const openFile = (file) => file && openSample({ id: "upload", title: file.name || "Ảnh của bạn", mode: $("mode").value }, URL.createObjectURL(file));

/* ---------- Máy ảnh ---------- */
let stream = null;
function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("camera-view").hidden = true;
}
async function openCamera() {
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1920 } } }); } catch {
    $("answer").textContent = "Không mở được máy ảnh"; $("detail").textContent = "Hãy cho phép trang dùng máy ảnh, hoặc tải ảnh lên.";
    return;
  }
  $("video").srcObject = stream;
  $("camera-view").hidden = false;
}
async function snap() {
  const v = $("video"), c = el("canvas", { width: v.videoWidth, height: v.videoHeight });
  if (!c.width) return; // máy ảnh chưa kịp lên hình
  c.getContext("2d").drawImage(v, 0, 0);
  closeCamera();
  busy("Đang xử lý ảnh vừa chụp");
  $("answer").textContent = "Đang soi"; $("detail").textContent = ""; $("findings").replaceChildren();
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.95));
  openFile(new File([blob], "Ảnh chụp.jpg"));
}

/* ---------- So các mô hình ---------- */
let four = [];
function drawFour() {
  four.forEach(({ found, host, note, img, sample }) => {
    const { items, missed, hits, wrong } = judge(found, sample.truth, img, lab.conf);
    overlay(host, img, [...missed.map((b) => ({ ...b, kind: "miss" })), ...items.map((b) => ({ ...b, kind: b.correct === false ? "bad" : "good" }))]);
    note.textContent = hits === null ? `Tìm thấy ${items.length} chỗ` : `Đúng ${hits} trên ${sample.truth.length}, báo nhầm ${wrong}`;
  });
}
export async function compareAll() {
  if (!lab.img) return;
  const { img, sample } = lab, box = $("four");
  $("compare").disabled = true;
  box.replaceChildren(); four = []; box.hidden = false;
  try {
    for (const [id, name] of Object.entries(MODELS)) {
      const host = el("div", { className: "shot" }, img.cloneNode()), note = el("span", {}, "Đang soi");
      box.append(el("figure", {}, host, el("figcaption", {}, el("b", {}, `Học từ: ${name[0].toLowerCase()}${name.slice(1)}`), note)));
      const r = await detectIn(img, { model: id, mode: sample.mode, progress: (m) => { note.textContent = m.type === "load" ? `Đang tải mô hình, ${Math.round(m.p * 100)}%` : `Đang quét, ${Math.round(m.p * 100)}%`; } });
      four.push({ found: r.found, host, note, img, sample });
      drawFour();
    }
  } catch (e) {
    console.error(e);
    box.append(el("p", {}, "Không tải được mô hình. Kiểm tra kết nối mạng rồi bấm lại."));
  }
  $("compare").disabled = false;
}

/* ---------- Kết quả mang đi ---------- */
const COLOR = { good: "#1f54e0", bad: "#d92b26", miss: "#000000" };
/** Ảnh có khung và số thứ tự, đủ nét để in. */
function annotated(list) {
  const { img } = lab, k = Math.max(1, 1400 / Math.max(img.naturalWidth, img.naturalHeight));
  const W = Math.round(img.naturalWidth * k), H = Math.round(img.naturalHeight * k), c = el("canvas", { width: W, height: H }), g = c.getContext("2d");
  const lw = Math.max(W, H) / 380, pad = lw * 2.4, font = Math.max(W, H) / 46;
  g.drawImage(img, 0, 0, W, H);
  g.font = `680 ${font}px Archivo, sans-serif`; g.textBaseline = "bottom";
  list.forEach((b, i) => {
    const r = [b.x1 * W - pad, b.y1 * H - pad, (b.x2 - b.x1) * W + 2 * pad, (b.y2 - b.y1) * H + 2 * pad];
    g.lineWidth = lw * 2.4; g.strokeStyle = "#fff"; g.strokeRect(...r);
    g.lineWidth = lw; g.strokeStyle = COLOR[b.kind]; g.strokeRect(...r);
    const n = String(i + 1), x = Math.min(W - font, Math.max(2, r[0])), y = r[1] > font * 1.2 ? r[1] - lw : r[1] + r[3] + font * 1.15;
    g.lineWidth = lw * 2.6; g.strokeStyle = "#fff"; g.strokeText(n, x, y);
    g.fillStyle = COLOR[b.kind]; g.fillText(n, x, y);
  });
  return c;
}
const reported = () => lab.marks.filter((b) => b.kind !== "miss");
const where = (b) => [Math.round(((b.x1 + b.x2) / 2) * lab.img.naturalWidth), Math.round(((b.y1 + b.y2) / 2) * lab.img.naturalHeight)];

function printReport() {
  if (!lab.found) return;
  const list = reported(), when = new Date().toLocaleString("vi-VN", { dateStyle: "long", timeStyle: "short" });
  const row = (cells, tag = "td") => el("tr", {}, ...cells.map((c) => el(tag, {}, String(c))));
  const facts = [["Ảnh", lab.sample.title], ["Kích thước", `${int(lab.img.naturalWidth)} × ${int(lab.img.naturalHeight)} pixel`], ["Thời điểm", when],
    ["Mô hình", `${MODELS[lab.model]}${$("careful").checked ? ", soi kỹ" : ""}`], ["Ngưỡng tin cậy", `${Math.round(lab.conf * 100)}%`]];
  $("report").replaceChildren(
    el("h1", {}, "Phiếu kiểm tra bo mạch"),
    el("p", { className: "result" }, list.length ? `Nghi có ${list.length} lỗi, cần người kiểm tra lại` : "Không phát hiện lỗi ở ngưỡng đã chọn"),
    el("dl", {}, ...facts.flatMap(([a, b]) => [el("dt", {}, a), el("dd", {}, b)])),
    el("img", { src: annotated(list.map((b) => ({ ...b, kind: "good" }))).toDataURL("image/jpeg", 0.9), alt: "" }),
    el("table", {}, el("thead", {}, row(["Số", "Loại lỗi", "Tâm lỗi (x, y)", "Rộng × cao", "Tin cậy"], "th")), el("tbody", {}, ...list.map((b, i) =>
      row([i + 1, VI[b.cls], where(b).join(", "), `${Math.round((b.x2 - b.x1) * lab.img.naturalWidth)} × ${Math.round((b.y2 - b.y1) * lab.img.naturalHeight)}`, `${Math.round(b.score * 100)}%`])))),
    el("p", { className: "small" }, "Phiếu do mô hình YOLO11n lập tự động trong một đồ án môn học. Không thay cho kiểm tra điện và kiểm tra bằng mắt."),
  );
  const pic = $("report").querySelector("img");
  pic.decode().then(() => print());
}
function saveCsv() {
  if (!lab.found) return;
  save(csv([["Số", "Loại lỗi", "Tâm x (px)", "Tâm y (px)", "Rộng (px)", "Cao (px)", "Tin cậy"], ...reported().map((b, i) =>
    [i + 1, VI[b.cls], ...where(b), Math.round((b.x2 - b.x1) * lab.img.naturalWidth), Math.round((b.y2 - b.y1) * lab.img.naturalHeight), num(b.score)])]), `loi-${lab.sample.id}.csv`, "text/csv;charset=utf-8");
}

export function setup(samples) {
  samples.forEach((s) => {
    const b = el("button", { type: "button", title: s.title, onclick: () => openSample(s, `samples/${s.id}.jpg`) }, el("img", { src: `samples/${s.id}.jpg`, alt: s.title, loading: "lazy" }));
    b.dataset.id = s.id;
    $("strip").append(b);
  });
  $("file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };
  stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("drop"); };
  stage.ondragleave = () => stage.classList.remove("drop");
  stage.ondrop = (e) => { e.preventDefault(); stage.classList.remove("drop"); openFile(e.dataTransfer.files[0]); };
  for (const [id, name] of Object.entries(MODELS)) $("model").append(el("option", { value: id }, name));
  $("model").onchange = (e) => { lab.model = e.target.value; scan(); };
  $("careful").onchange = scan;
  $("mode").onchange = () => { lab.sample.mode = $("mode").value; $("four").hidden = true; scan(); };
  $("conf").oninput = (e) => { lab.conf = e.target.value / 100; $("conf-out").textContent = `${e.target.value}%`; paint(); if (!$("four").hidden) drawFour(); };
  $("whole").onclick = () => focus(-1);
  $("compare").onclick = compareAll;
  $("print").onclick = printReport;
  $("csv").onclick = saveCsv;
  $("save").onclick = () => lab.found && annotated(reported()).toBlob((b) => save(b, `ket-qua-${lab.sample.id}.png`));
  $("camera").hidden = !navigator.mediaDevices?.getUserMedia;
  $("camera").onclick = openCamera;
  $("snap").onclick = snap;
  $("camera-close").onclick = closeCamera;
  let last = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== last) { last = innerWidth; focus(-1); } });
}
