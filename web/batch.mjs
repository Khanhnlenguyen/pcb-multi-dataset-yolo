// Chế độ "Soi cả lô": nhiều ảnh một lượt, ra bảng đạt hay không đạt.
import { $, VI, csv, detectIn, el, num, overlay, picture, save } from "./ui.mjs";
import { openSample } from "./single.mjs";

let rows = [], turn = 0;
const summary = (items) => { const n = VI.map((_, c) => items.filter((b) => b.cls === c).length); return VI.map((v, c) => (n[c] ? `${n[c]} ${v.toLowerCase()}` : "")).filter(Boolean).join(", "); };

async function start(list) {
  const mine = ++turn, body = $("batch-body");
  rows = []; body.replaceChildren();
  $("batch-table").hidden = false; $("batch-csv").disabled = true;
  const cells = list.map((job) => {
    const host = el("div", { className: "shot" }), state = el("td", {}, "Đang chờ"), kinds = el("td", {}), count = el("td", { className: "n" });
    body.append(el("tr", {}, el("td", {}, host), el("th", { scope: "row" }, job.title), count, kinds, state));
    return { host, state, kinds, count };
  });
  let bad = 0;
  for (const [i, job] of list.entries()) {
    const c = cells[i];
    $("batch-answer").textContent = `Đang soi ảnh ${i + 1} trên ${list.length}`;
    c.state.textContent = "Đang soi";
    try {
      const img = await picture(job.src, job.title), { found, ms } = await detectIn(img, { mode: job.mode, careful: $("batch-careful").checked });
      if (mine !== turn) return;
      const items = found.filter((b) => b.score >= 0.5);
      c.host.append(img); overlay(c.host, img, items.map((b) => ({ ...b, kind: "good" })));
      c.count.textContent = items.length; c.kinds.textContent = summary(items) || "Không có";
      const verdict = items.length ? "Cần xem lại" : "Đạt";
      c.state.replaceChildren(el("span", { className: items.length ? "fail" : "pass" }, verdict),
        el("button", { type: "button", className: "link", onclick: () => { $("tab-one").click(); openSample({ id: job.id, title: job.title, mode: job.mode, truth: job.truth }, job.src); } }, "Mở ảnh"));
      bad += items.length > 0;
      rows.push([job.title, items.length, summary(items), verdict, num(ms / 1000, 1)]);
    } catch (e) {
      if (mine !== turn) return;
      console.error(e);
      c.state.textContent = "Không soi được";
      rows.push([job.title, "", "", "Không soi được", ""]);
    }
  }
  $("batch-answer").textContent = `Xong ${list.length} ảnh: ${bad} ảnh cần xem lại, ${rows.filter((r) => r[3] === "Đạt").length} ảnh đạt`;
  $("batch-csv").disabled = false;
}

export function setup(samples, pairs) {
  $("batch-files").onchange = (e) => {
    const files = [...e.target.files];
    e.target.value = "";
    if (files.length) start(files.map((f, i) => ({ id: `lo-${i + 1}`, title: f.name, src: URL.createObjectURL(f), mode: $("batch-mode").value })));
  };
  $("batch-demo").onclick = () => start([ // chín bo có lỗi và hai bo lành
    ...samples.map((s) => ({ ...s, src: `samples/${s.id}.jpg` })),
    ...pairs.slice(0, 2).map((p, i) => ({ id: p.ref, title: `Bo lành ${i + 1}`, src: `samples/${p.ref}.jpg`, mode: "board", truth: [] })),
  ]);
  $("batch-csv").onclick = () => save(csv([["Ảnh", "Số lỗi", "Loại lỗi", "Kết luận", "Giây"], ...rows]), "ket-qua-lo.csv", "text/csv;charset=utf-8");
}
