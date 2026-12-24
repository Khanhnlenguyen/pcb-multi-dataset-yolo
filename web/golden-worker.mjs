import { inspect, project } from "./golden.mjs";

// Khớp bo chuẩn vào khung ảnh đang soi, tìm chỗ khác, và trả về bo chuẩn đã xoay để hai ảnh chồng khít lên nhau.
self.onmessage = ({ data: { id, ref, img, options } }) => {
  try {
    const t0 = performance.now();
    const { m, match, spots } = inspect(ref, img, options);
    const { width: w, height: h } = img, out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const [u, v] = project(m, x, y), d = (y * w + x) * 4, x0 = Math.floor(u), y0 = Math.floor(v);
        if (x0 < 0 || y0 < 0 || x0 >= ref.width - 1 || y0 >= ref.height - 1) continue;
        const fx = u - x0, fy = v - y0, s = (y0 * ref.width + x0) * 4, r = ref.width * 4;
        for (let c = 0; c < 3; c++) {
          out[d + c] = (ref.rgba[s + c] * (1 - fx) + ref.rgba[s + 4 + c] * fx) * (1 - fy) + (ref.rgba[s + r + c] * (1 - fx) + ref.rgba[s + r + 4 + c] * fx) * fy;
        }
        out[d + 3] = 255;
      }
    }
    self.postMessage({ id, match, spots, warped: out, width: w, height: h, ms: performance.now() - t0 }, [out.buffer]);
  } catch (e) {
    self.postMessage({ id, error: e.message });
  }
};
