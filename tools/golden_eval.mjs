// Đo cách so với bo chuẩn trên dữ liệu có nhãn.
//   python -m pcbyolo.golden_pairs --raw PCB_DATASET_YOLO --out data/golden
//   node tools/golden_eval.mjs data/golden results/golden.json
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { align, inspect, project, toGray } from "../web/golden.mjs";

const [dir, report] = process.argv.slice(2), rows = JSON.parse(readFileSync(`${dir}/pairs.json`));
const load = (name, [width, height]) => ({ rgba: new Uint8Array(readFileSync(`${dir}/${name}.bin`)), width, height });

/** Bo chuẩn cho bo vàng: trung vị của ba tấm khác cùng mẫu, sau khi khớp về cùng khung. */
function reference(row) {
  const [first, ...rest] = rows.filter((r) => r.group === row.group && r !== row).slice(0, 3);
  const name = `ref_${row.img}`, a = load(first.img, first.size), { width: w, height: h } = a;
  if (existsSync(`${dir}/${name}.bin`)) return [name, first.size];
  const layers = [a.rgba, ...rest.map((r) => {
    const b = load(r.img, r.size), { m } = align(toGray(b.rgba, b.width, b.height), toGray(a.rgba, w, h)), out = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const [u, v] = project(m, x, y), i = Math.min(b.width - 1, Math.max(0, Math.round(u))), j = Math.min(b.height - 1, Math.max(0, Math.round(v)));
        for (let c = 0; c < 3; c++) out[(y * w + x) * 4 + c] = b.rgba[(j * b.width + i) * 4 + c];
      }
    }
    return out;
  })];
  const mid = new Uint8Array(w * h * 4).fill(255);
  for (let i = 0; i < mid.length; i++) if (i % 4 < 3) mid[i] = layers.map((l) => l[i]).sort((p, q) => p - q)[1];
  writeFileSync(`${dir}/${name}.bin`, mid);
  return [name, first.size];
}

const touch = (a, b) => Math.min(a.x2, b.x2) > Math.max(a.x1, b.x1) && Math.min(a.y2, b.y2) > Math.max(a.y1, b.y1);
const total = {}, detail = [];
for (const row of rows) {
  const [ref, size] = row.ref ? [row.ref, row.ref_size] : reference(row);
  const { m, match, spots } = inspect(load(ref, size), load(row.img, row.size));
  const truth = row.labels.map(([cls, x, y, w, h]) => ({ cls, x1: x - w / 2, y1: y - h / 2, x2: x + w / 2, y2: y + h / 2 }));
  const t = (total[row.set] ??= { images: 0, defects: 0, found: 0, extra: 0 });
  t.images++; t.defects += truth.length;
  t.found += truth.filter((d) => spots.some((s) => touch(s, d))).length;
  t.extra += spots.filter((s) => !truth.some((d) => touch(s, d))).length;
  detail.push({ set: row.set, img: row.img, file: row.file, ref, ref_size: size, size: row.size, match, m, truth, spots });
}
console.log(total);
writeFileSync(`${dir}/found.json`, JSON.stringify(detail));
if (report) writeFileSync(report, JSON.stringify(total, null, 1) + "\n");
