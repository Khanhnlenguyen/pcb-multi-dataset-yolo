import { $ } from "./ui.mjs";
import { hero } from "./hero.mjs";
import * as single from "./single.mjs";
import * as golden from "./golden-view.mjs";
import * as batch from "./batch.mjs";
import * as game from "./game.mjs";
import * as story from "./story.mjs";

const [samples, results] = await Promise.all(["samples", "results"].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));

hero(samples.repair);
single.setup(samples.lab);
const startGolden = golden.setup(samples.golden);
batch.setup(samples.lab, samples.golden);
game.setup(samples.lab);
story.setup(results);

const tabs = [...document.querySelectorAll('[role="tab"]')];
function pick(tab, move = false) {
  tabs.forEach((t) => {
    const on = t === tab;
    t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  });
  if (move) tab.focus();
  if (tab.id === "tab-pair") startGolden();
  if (tab.id !== "tab-game") game.leave();
}
tabs.forEach((t, i) => {
  t.onclick = () => pick(t);
  t.onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); pick(tabs[(i + d + tabs.length) % tabs.length], true); } };
});

// Mở một bo nền vàng rồi chạy mọi mô hình trên đó
$("see-new").onclick = async () => {
  const s = samples.lab.find((v) => v.id === "ngoai-1");
  pick($("tab-one"));
  $("soi").scrollIntoView();
  await single.openSample(s, `samples/${s.id}.jpg`);
  single.compareAll();
};
single.openSample(samples.lab[0], `samples/${samples.lab[0].id}.jpg`);

// Lưu trang để dùng khi mất mạng; bỏ qua khi đang phát triển trên máy
if ("serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js").catch(() => {});
