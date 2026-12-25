// GitHub Pages không cho đặt header để trình duyệt chạy đa luồng, nên sw.js thêm header thay.
// Header chỉ có tác dụng từ lần tải sau, vì vậy lần mở đầu tiên trang tự tải lại một lần.
const TRIED = "isolate-tried";

async function isolate() {
  if (self.crossOriginIsolated !== false || location.protocol !== "https:" || !("serviceWorker" in navigator)) return false;
  try {
    if (sessionStorage.getItem(TRIED)) return false;
    await navigator.serviceWorker.register("sw.js");
    await Promise.race([navigator.serviceWorker.ready, new Promise((_, no) => setTimeout(no, 4000))]);
    sessionStorage.setItem(TRIED, "1");
    location.reload();
    return true;
  } catch {
    return false;   // vẫn chạy được, chỉ là một luồng
  }
}

if (!(await isolate())) await import("./app.js");
