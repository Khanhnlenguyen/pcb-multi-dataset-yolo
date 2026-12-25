// Cho phép dùng trang khi mất mạng. Tệp nặng, ít đổi (mô hình, bộ chạy, phông chữ) lấy từ bộ nhớ đệm trước;
// phần còn lại luôn hỏi mạng trước để không ai kẹt ở bản cũ. Đổi VERSION mỗi khi thay mô hình.
const VERSION = "pcb-4";
const HEAVY = /\/(models\/.+\.onnx|vendor\/|fonts\/)/;

// Thêm hai header cho phép chạy đa luồng khi máy chủ không đặt sẵn (GitHub Pages)
function isolated(res) {
  if (res.type === "opaque" || res.type === "opaqueredirect" || res.headers.has("Cross-Origin-Embedder-Policy")) return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith("pcb-") && k !== VERSION) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(VERSION), saved = await cache.match(e.request);
    if (saved && HEAVY.test(url.pathname)) return isolated(saved);
    try {
      const fresh = await fetch(e.request);
      if (fresh.status === 200) cache.put(e.request, fresh.clone());
      return isolated(fresh);
    } catch (err) {
      if (saved) return isolated(saved);
      throw err;
    }
  })());
});
