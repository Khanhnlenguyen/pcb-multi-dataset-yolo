import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const source = await readFile(new URL("../web/sw.js", import.meta.url), "utf8");

function load({ fetch, stored = {} }) {
  const on = {}, names = new Set(Object.keys(stored));
  const caches = {
    keys: async () => [...names],
    delete: async (k) => names.delete(k),
    open: async () => ({ match: async (r) => stored.saved?.[r.url]?.clone(), put: () => {} }),
  };
  const self = { addEventListener: (k, f) => { on[k] = f; }, skipWaiting() {}, clients: { claim: async () => {} } };
  vm.runInNewContext(source, { self, caches, fetch, URL, Response, Headers, location: { origin: "https://a.test" } });
  const get = async (url) => {
    let answer;
    on.fetch({ request: { url, method: "GET" }, respondWith: (p) => { answer = p; } });
    return answer;
  };
  return { on, names, get };
}

test("service worker thêm header đa luồng khi máy chủ không có, và giữ nguyên nội dung", async () => {
  const { get } = load({ fetch: async () => new Response("xin chào", { status: 200, headers: { "content-type": "text/html" } }) });
  const res = await get("https://a.test/x/index.html");
  assert.equal(res.headers.get("cross-origin-opener-policy"), "same-origin");
  assert.equal(res.headers.get("cross-origin-embedder-policy"), "require-corp");
  assert.equal(res.headers.get("content-type"), "text/html");
  assert.equal(await res.text(), "xin chào");
  assert.equal(await get("https://khac.test/anh.jpg"), undefined, "không đụng tới tệp của trang khác");
});

test("mất mạng thì dùng bản đã lưu, vẫn có header", async () => {
  const url = "https://a.test/x/app.js";
  const { get } = load({ fetch: async () => { throw new TypeError("mất mạng"); }, stored: { saved: { [url]: new Response("đã lưu") } } });
  const res = await get(url);
  assert.equal(await res.text(), "đã lưu");
  assert.equal(res.headers.get("cross-origin-embedder-policy"), "require-corp");
});

test("chỉ xóa bộ nhớ đệm cũ của trang này, không đụng trang khác cùng tên miền", async () => {
  const { on, names } = load({ fetch, stored: { "pcb-1": {}, "trang-khac": {} } });
  let done; on.activate({ waitUntil: (p) => { done = p; } }); await done;
  assert.deepEqual([...names], ["trang-khac"]);
});
