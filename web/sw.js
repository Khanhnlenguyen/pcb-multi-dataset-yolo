// Cho phép dùng trang khi mất mạng. Tệp nặng, ít đổi (mô hình, bộ chạy, phông chữ) lấy từ bộ nhớ đệm trước;
// phần còn lại luôn hỏi mạng trước để không ai kẹt ở bản cũ. Đổi VERSION mỗi khi thay mô hình.
const VERSION = "pcb-3";
const HEAVY = /\/(models\/.+\.onnx|vendor\/|fonts\/)/;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== VERSION) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(VERSION), saved = await cache.match(e.request);
    if (saved && HEAVY.test(url.pathname)) return saved;
    try {
      const fresh = await fetch(e.request);
      if (fresh.status === 200) cache.put(e.request, fresh.clone());
      return fresh;
    } catch (err) {
      if (saved) return saved;
      throw err;
    }
  })());
});
