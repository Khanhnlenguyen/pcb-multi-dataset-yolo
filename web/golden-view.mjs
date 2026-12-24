// Chế độ "So với bo chuẩn": khớp hai ảnh, gạt qua lại để so, và đối chiếu chéo với mô hình.
import { $, VI, crop, detectIn, el, overlay, picture, pixels } from "./ui.mjs";

const worker = new Worker(new URL("./golden-worker.mjs", import.meta.url), { type: "module" });
const run = (ref, img) => new Promise((resolve, reject) => {
  worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data));
  worker.onerror = (e) => reject(new Error(e.message));
  worker.postMessage({ ref, img, options: { least: 6 } });
});
const view = { ref: null, img: null, truth: null, spots: [], found: [], turn: 0, blink: 0 };
const host = $("pair-shot");
const touch = (a, b) => Math.min(a.x2, b.x2) > Math.max(a.x1, b.x1) && Math.min(a.y2, b.y2) > Math.max(a.y1, b.y1);
const fit = (img) => { const k = Math.min(1, 1200 / Math.max(img.naturalWidth, img.naturalHeight)); return pixels(img, Math.round(img.naturalWidth * k), Math.round(img.naturalHeight * k)); };
const swipe = (v) => { $("golden-layer")?.style.setProperty("clip-path", `inset(0 ${100 - v}% 0 0)`); $("pair-line").style.left = `${v}%`; };

function stopBlink() { clearInterval(view.blink); view.blink = 0; $("blink").setAttribute("aria-pressed", "false"); swipe($("swipe").value); }

function paint(animate = false) {
  const need = (Number($("strict").max) - $("strict").value) ** 2 / 40 + 8; // diện tích nhỏ nhất, tính bằng pixel
  const spots = view.spots.filter((s) => s.area >= need), models = view.found.filter((b) => b.score >= 0.35);
  const rows = spots.map((s) => { const m = models.find((b) => touch(b, s)); return m ? { ...s, ...m, kind: "good", both: true } : { ...s, kind: "gold" }; });
  models.filter((b) => b.score >= 0.5 && !spots.some((s) => touch(s, b))).forEach((b) => rows.push({ ...b, kind: "bad" }));
  const unique = rows.filter((r, i) => r.kind !== "good" || rows.findIndex((q) => q.x1 === r.x1 && q.y1 === r.y1 && q.cls === r.cls) === i);
  const order = { good: 0, gold: 1, bad: 2 };
  unique.sort((a, b) => order[a.kind] - order[b.kind]);
  const name = (r) => (r.kind === "gold" ? "Khác bo chuẩn" : VI[r.cls]);
  overlay(host, view.img, unique.map((r) => ({ ...r, title: name(r) })), animate);
  const count = (k) => unique.filter((r) => r.kind === k).length, both = count("good"), only = count("gold");
  $("pair-answer").textContent = both || only ? `${both} chỗ cả hai cách cùng báo` : "Hai bo giống nhau";
  let extra = only ? `Thêm ${only} chỗ khác bo chuẩn mà mô hình không nhận ra, nên xem lại bằng mắt.` : "";
  if (view.truth) extra += `${extra && " "}Bo này có ${view.truth.length} lỗi thật, hai cách cộng lại tìm được ${view.truth.filter((t) => unique.some((r) => touch(r, t))).length}.`;
  $("pair-detail").textContent = extra;
  $("pair-list").replaceChildren(...unique.slice(0, 40).map((r) => el("li", {}, el("div", { className: r.kind }, crop(view.img, r),
    el("span", {}, el("b", {}, name(r)), { good: "Cả hai cùng báo", gold: "Chỉ so ảnh mới thấy", bad: "Chỉ mô hình báo, bo chuẩn cũng có" }[r.kind])))));
}

async function compare() {
  if (!view.ref || !view.img) { $("pair-answer").textContent = view.ref ? "Chọn thêm ảnh bo cần soi" : "Chọn thêm ảnh bo chuẩn"; $("pair-detail").textContent = ""; return; }
  const turn = ++view.turn;
  stopBlink();
  host.replaceChildren(view.img.cloneNode(), $("pair-line"));
  $("pair-line").hidden = true;
  $("pair-list").replaceChildren();
  $("pair-busy").hidden = false; $("pair-busy-text").textContent = "Đang khớp hai bo mạch";
  $("pair-answer").textContent = "Đang so sánh"; $("pair-detail").textContent = "";
  try {
    const r = await run(fit(view.ref), fit(view.img));
    if (turn !== view.turn) return;
    const layer = el("canvas", { width: r.width, height: r.height, id: "golden-layer" });
    layer.getContext("2d").putImageData(new ImageData(r.warped, r.width, r.height), 0, 0);
    host.append(layer, $("pair-line"));
    $("pair-line").hidden = false;
    swipe($("swipe").value);
    if (r.match < 0.35) {
      $("pair-busy").hidden = true;
      $("pair-answer").textContent = "Không khớp được hai ảnh"; $("pair-detail").textContent = "Hãy dùng hai ảnh chụp cùng một mẫu bo, thấy trọn cả bo.";
      return;
    }
    view.spots = r.spots; view.found = [];
    paint(true);
    $("pair-busy-text").textContent = "Mô hình đang kiểm tra chéo";
    view.found = (await detectIn(view.img, { mode: "board" })).found;
    if (turn !== view.turn) return;
    paint();
  } catch (e) {
    if (turn !== view.turn) return;
    console.error(e);
    $("pair-answer").textContent = "Chưa so sánh được"; $("pair-detail").textContent = "Thử lại với ảnh khác, hoặc kiểm tra kết nối mạng.";
  }
  $("pair-busy").hidden = true;
}

const put = (slot, img) => { view[slot] = img; $(`slot-${slot}`).replaceChildren(img.cloneNode()); };
async function choose(pair) {
  document.querySelectorAll("#pairs button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === pair.img));
  const [ref, img] = await Promise.all([picture(`samples/${pair.ref}.jpg`, "Bo chuẩn"), picture(`samples/${pair.img}.jpg`, "Bo cần soi")]);
  put("ref", ref); put("img", img); view.truth = pair.truth;
  compare();
}

export function setup(pairs) {
  pairs.forEach((p) => {
    const b = el("button", { type: "button", onclick: () => choose(p) }, el("img", { src: `samples/${p.img}.jpg`, alt: "", loading: "lazy" }), el("span", {}, p.title));
    b.dataset.id = p.img;
    $("pairs").append(b);
  });
  for (const slot of ["ref", "img"]) {
    $(`file-${slot}`).onchange = async (e) => {
      const f = e.target.files[0];
      e.target.value = "";
      if (!f) return;
      try { put(slot, await picture(URL.createObjectURL(f))); } catch { $("pair-answer").textContent = "Không mở được tệp này"; return; }
      if (view.truth) { view.truth = null; const other = slot === "ref" ? "img" : "ref"; view[other] = null; $(`slot-${other}`).replaceChildren(); }
      document.querySelectorAll("#pairs button").forEach((b) => b.setAttribute("aria-pressed", "false"));
      compare();
    };
  }
  $("swipe").oninput = (e) => { if (view.blink) stopBlink(); swipe(e.target.value); };
  $("strict").oninput = () => view.spots.length && paint();
  $("blink").onclick = () => {
    if (view.blink) { stopBlink(); return; }
    let on = false;
    $("blink").setAttribute("aria-pressed", "true");
    view.blink = setInterval(() => { on = !on; swipe(on ? 100 : 0); }, 450);
  };
  let started = false;
  return () => { if (!started) { started = true; choose(pairs[0]); } };
}
