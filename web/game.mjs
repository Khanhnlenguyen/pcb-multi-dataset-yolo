// Chế độ "Thi với mô hình": người chơi tự tìm lỗi trong thời gian giới hạn, rồi so với mô hình.
import { $, VI, detectIn, el, judge, num, overlay, picture, svg } from "./ui.mjs";

const ORDER = [["can-canh-1", 20], ["nhi-phan-1", 25], ["ngoai-1", 30], ["bo-thieu-lo", 40], ["ngoai-2", 45]];
const game = { round: 0, img: null, truth: [], got: new Set(), slips: 0, end: 0, timer: 0, on: false, model: null, total: [0, 0, 0] };
const host = $("game-shot"), lens = $("lens");

function clock() {
  const left = Math.max(0, game.end - performance.now()), all = ORDER[game.round][1] * 1000;
  $("game-time").value = left / all;
  $("game-left").textContent = `${Math.ceil(left / 1000)} giây`;
  if (left <= 0) finish();
}
function score() { $("game-answer").textContent = `Đã tìm được ${game.got.size} trên ${game.truth.length} lỗi`; $("game-detail").textContent = game.slips ? `Bấm nhầm ${game.slips} lần.` : "Bấm vào chỗ bạn thấy bất thường."; }

async function begin() {
  const [id, seconds] = ORDER[game.round], s = game.samples.find((v) => v.id === id);
  $("game-go").disabled = true;
  game.img = await picture(`samples/${id}.jpg`, `Vòng ${game.round + 1}: ${s.title}`);
  game.truth = s.truth; game.got = new Set(); game.slips = 0;
  game.model = detectIn(game.img, { mode: s.mode }).catch(() => null); // mô hình làm bài cùng lúc
  host.replaceChildren(game.img, svg("svg", { viewBox: `0 0 ${game.img.naturalWidth} ${game.img.naturalHeight}`, class: "taps", "aria-hidden": "true" }), lens);
  lens.style.backgroundImage = `url(samples/${id}.jpg)`;
  $("game-cover").hidden = true; $("game-result").hidden = true; $("game-clock").hidden = false; $("game-stop").hidden = false;
  game.on = true; game.end = performance.now() + seconds * 1000;
  clearInterval(game.timer); game.timer = setInterval(clock, 100);
  score(); clock();
}

function tap(e) {
  if (!game.on) return;
  const r = host.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height, near = 0.022;
  const i = game.truth.findIndex((t, k) => !game.got.has(k) && x > t.x1 - near && x < t.x2 + near && y > t.y1 - near && y < t.y2 + near);
  const layer = host.querySelector("svg.taps"), W = game.img.naturalWidth, H = game.img.naturalHeight;
  svg("circle", { cx: x * W, cy: y * H, r: Math.max(W, H) * 0.022, class: i >= 0 ? "yes" : "no" }, layer);
  if (i >= 0) game.got.add(i); else game.slips++;
  score();
  if (game.got.size === game.truth.length) finish();
}

async function finish() {
  if (!game.on) return;
  game.on = false; clearInterval(game.timer);
  $("game-clock").hidden = true; $("game-stop").hidden = true; lens.hidden = true;
  const used = ORDER[game.round][1] - Math.max(0, (game.end - performance.now()) / 1000);
  $("game-detail").textContent = "Đang chờ mô hình nộp bài.";
  const r = await game.model, m = r ? judge(r.found, game.truth, game.img, 0.5) : { hits: 0, wrong: 0 };
  overlay(host, game.img, game.truth.map((t, i) => ({ ...t, kind: game.got.has(i) ? "good" : "miss", title: VI[t.cls] })), true);
  game.total[0] += game.got.size; game.total[1] += m.hits; game.total[2] += game.truth.length;
  const you = game.got.size - game.slips * 0.25, it = m.hits - m.wrong * 0.25; // bấm nhầm và báo nhầm đều bị trừ như nhau
  $("game-answer").textContent = you > it ? "Bạn thắng vòng này" : you < it ? "Mô hình thắng vòng này" : "Hòa";
  $("game-detail").textContent = "Nét đứt là lỗi bạn chưa tìm ra.";
  const row = (who, hits, wrong, time) => el("tr", {}, el("th", { scope: "row" }, who), el("td", {}, `${hits} trên ${game.truth.length}`), el("td", {}, String(wrong)), el("td", {}, `${num(time, 1)} giây`));
  $("game-table").replaceChildren(row("Bạn", game.got.size, game.slips, used), row("Mô hình", m.hits, m.wrong, (r?.ms ?? 0) / 1000));
  $("game-result").hidden = false;
  game.round = (game.round + 1) % ORDER.length;
  const again = game.round === 0;
  $("game-total").textContent = again ? `Hết năm vòng: bạn tìm được ${game.total[0]}, mô hình tìm được ${game.total[1]} trên ${game.total[2]} lỗi.` : "";
  if (again) game.total = [0, 0, 0];
  $("game-next").textContent = again ? "Chơi lại từ đầu" : `Sang vòng ${game.round + 1}`;
}

export function setup(samples) {
  game.samples = samples;
  $("game-go").onclick = begin; $("game-next").onclick = begin; $("game-stop").onclick = finish;
  host.onclick = tap;
  host.onpointermove = (e) => {
    if (!game.on || e.pointerType === "touch") { lens.hidden = true; return; }
    const r = host.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, z = 3, s = 150;
    lens.hidden = x < 0 || y < 0 || x > r.width || y > r.height;
    lens.style.transform = `translate(${x - s / 2}px, ${y - s / 2}px)`;
    lens.style.backgroundSize = `${r.width * z}px ${r.height * z}px`;
    lens.style.backgroundPosition = `${s / 2 - x * z}px ${s / 2 - y * z}px`;
  };
  host.onpointerleave = () => { lens.hidden = true; };
}
export const leave = () => { if (game.on) finish(); };
