// So một cặp ảnh rồi in kết quả JSON, dùng để vẽ hình cho README.
//   node tools/golden_sample.mjs chuan.bin 640 640 soi.bin 640 640     (tệp .bin là RGBA thô)
import { readFileSync } from "node:fs";
import { inspect } from "../web/golden.mjs";

const [a, aw, ah, b, bw, bh] = process.argv.slice(2);
const load = (file, w, h) => ({ rgba: new Uint8Array(readFileSync(file)), width: +w, height: +h });
const { m, match, spots } = inspect(load(a, aw, ah), load(b, bw, bh));
console.log(JSON.stringify({ m, match, spots }));
