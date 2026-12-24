// So một bo mạch với bo chuẩn: khớp hai ảnh rồi tìm chỗ khác nhau. Không cần mô hình, không cần huấn luyện.
//
// 1. Biến đổi Fourier-Mellin cho biết góc xoay, tỉ lệ và độ dời giữa hai ảnh.
// 2. Gauss-Newton tinh chỉnh thành phép chiếu phối cảnh (8 tham số), bỏ qua điểm lạc vì đó có thể là lỗi.
// 3. Chọn kênh màu có đường mạch nổi rõ nhất. Nếu đồng tách hẳn khỏi nền, đổi ảnh thành bản đồ "có đồng hay không";
//    nếu không (bo phủ xanh), cân lại độ sáng của bo chuẩn theo ảnh đang soi.
// 4. Mỗi điểm phải giống ít nhất một điểm lân cận tương ứng trên bo chuẩn; không giống điểm nào là khác.

const WORK = 1200; // cạnh dài khi so sánh

/* ---------- Công cụ ---------- */

export function toGray(rgba, w, h) {
  const g = new Float32Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) g[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) / 255;
  return { data: g, w, h };
}

/** Thu nhỏ bằng trung bình vùng, phóng to bằng nội suy tuyến tính. */
export function resize(im, w, h) {
  const out = new Float32Array(w * h), sx = im.w / w, sy = im.h / h;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (sx <= 1 && sy <= 1) { out[y * w + x] = sample(im, (x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5); continue; }
      const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.min(im.w, Math.round((x + 1) * sx)));
      const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.min(im.h, Math.round((y + 1) * sy)));
      let s = 0;
      for (let v = y0; v < y1; v++) for (let u = x0; u < x1; u++) s += im.data[v * im.w + u];
      out[y * w + x] = s / ((x1 - x0) * (y1 - y0));
    }
  }
  return { data: out, w, h };
}

function sample(im, x, y) {
  const { data, w, h } = im;
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = x | 0, y0 = y | 0, x1 = x0 + 1 < w ? x0 + 1 : x0, y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = x - x0, fy = y - y0;
  return (data[y0 * w + x0] * (1 - fx) + data[y0 * w + x1] * fx) * (1 - fy) + (data[y1 * w + x0] * (1 - fx) + data[y1 * w + x1] * fx) * fy;
}

/** Trung bình ô vuông cạnh 2r+1, tính bằng tổng tích lũy. */
export function boxBlur(im, r) {
  const { data, w, h } = im, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    let s = 0, n = 0;
    for (let x = 0; x < Math.min(r, w); x++) { s += data[y * w + x]; n++; }
    for (let x = 0; x < w; x++) {
      if (x + r < w) { s += data[y * w + x + r]; n++; }
      if (x - r - 1 >= 0) { s -= data[y * w + x - r - 1]; n--; }
      tmp[y * w + x] = s / n;
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0, n = 0;
    for (let y = 0; y < Math.min(r, h); y++) { s += tmp[y * w + x]; n++; }
    for (let y = 0; y < h; y++) {
      if (y + r < h) { s += tmp[(y + r) * w + x]; n++; }
      if (y - r - 1 >= 0) { s -= tmp[(y - r - 1) * w + x]; n--; }
      out[y * w + x] = s / n;
    }
  }
  return { data: out, w, h };
}

/** Lớn nhất (sign = 1) hoặc nhỏ nhất (sign = -1) trong ô vuông cạnh 2r+1. */
function extreme(im, r, sign) {
  const { data, w, h } = im, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const pass = (src, dst, n, m, a, b) => {
    for (let j = 0; j < m; j++) {
      for (let i = 0; i < n; i++) {
        let v = -Infinity;
        for (let k = Math.max(0, i - r); k <= Math.min(n - 1, i + r); k++) { const t = sign * src[j * b + k * a]; if (t > v) v = t; }
        dst[j * b + i * a] = sign * v;
      }
    }
  };
  pass(data, tmp, w, h, 1, w);
  pass(tmp, out, h, w, w, 1);
  return out;
}

/** Bỏ nền sáng không đều: chỉ giữ độ tương phản so với xung quanh. */
function flatten(im, r) {
  const mean = boxBlur(im, r), sq = boxBlur({ ...im, data: im.data.map((v) => v * v) }, r), out = new Float32Array(im.data.length);
  for (let i = 0; i < out.length; i++) out[i] = (im.data[i] - mean.data[i]) / (Math.sqrt(Math.max(0, sq.data[i] - mean.data[i] ** 2)) + 0.02);
  return { data: out, w: im.w, h: im.h };
}

function fft(re, im, n, inverse) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = ((inverse ? 2 : -2) * Math.PI) / len, half = len / 2;
    for (let k = 0; k < half; k++) {
      const c = Math.cos(a * k), s = Math.sin(a * k);
      for (let i = k; i < n; i += len) {
        const j = i + half, tr = re[j] * c - im[j] * s, ti = re[j] * s + im[j] * c;
        re[j] = re[i] - tr; im[j] = im[i] - ti; re[i] += tr; im[i] += ti;
      }
    }
  }
}

function fft2(re, im, n, inverse = false) {
  const a = new Float64Array(n), b = new Float64Array(n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) { a[x] = re[y * n + x]; b[x] = im[y * n + x]; }
    fft(a, b, n, inverse);
    for (let x = 0; x < n; x++) { re[y * n + x] = a[x]; im[y * n + x] = b[x]; }
  }
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { a[y] = re[y * n + x]; b[y] = im[y * n + x]; }
    fft(a, b, n, inverse);
    for (let y = 0; y < n; y++) { re[y * n + x] = a[y]; im[y * n + x] = b[y]; }
  }
}

/** Tương quan pha. Trả về độ dời (dx, dy) sao cho b(x) ≈ a(x - d), và độ nhọn của đỉnh. */
function phaseShift(a, b, n) {
  const ar = Float64Array.from(a), ai = new Float64Array(n * n), br = Float64Array.from(b), bi = new Float64Array(n * n);
  fft2(ar, ai, n); fft2(br, bi, n);
  for (let i = 0; i < n * n; i++) {
    const re = br[i] * ar[i] + bi[i] * ai[i], im = bi[i] * ar[i] - br[i] * ai[i], m = Math.hypot(re, im) + 1e-9;
    ar[i] = re / m; ai[i] = im / m;
  }
  fft2(ar, ai, n, true);
  let best = -Infinity, at = 0;
  for (let i = 0; i < n * n; i++) if (ar[i] > best) { best = ar[i]; at = i; }
  const x = at % n, y = (at / n) | 0;
  return { dx: x > n / 2 ? x - n : x, dy: y > n / 2 ? y - n : y, peak: best / (n * n) };
}

/* ---------- Khớp ảnh ---------- */

const mul = (A, B) => {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j];
  return o.map((v) => v / (o[8] || 1));
};
export function invert(m) {
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, k = a * A + b * B + c * C;
  const o = [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, C, b * g - a * h, a * e - b * d].map((v) => v / k);
  return o.map((v) => v / o[8]);
}
export const project = (m, x, y) => { const w = m[6] * x + m[7] * y + m[8]; return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w]; };

function warp(im, m, w, h, outside = 0) {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [u, v] = project(m, x, y);
      out[y * w + x] = u < -0.5 || v < -0.5 || u > im.w - 0.5 || v > im.h - 0.5 ? outside : sample(im, u, v);
    }
  }
  return { data: out, w, h };
}

/** Đặt ảnh vào giữa khung n×n; trả về ma trận từ khung về ảnh. */
function centred(im, n, fill) {
  const s = (fill * n) / Math.max(im.w, im.h), m = [1 / s, 0, im.w / 2 - n / 2 / s, 0, 1 / s, im.h / 2 - n / 2 / s, 0, 0, 1];
  const small = resize(im, Math.max(1, Math.round(im.w * s)), Math.max(1, Math.round(im.h * s)));
  const flat = flatten(small, Math.round(n / 16)), out = new Float32Array(n * n);
  const ox = (n - flat.w) / 2, oy = (n - flat.h) / 2;
  for (let y = 0; y < flat.h; y++) {
    for (let x = 0; x < flat.w; x++) { // làm mờ dần ở mép để cạnh ảnh không lấn át đường mạch
      const e = Math.min(x, y, flat.w - 1 - x, flat.h - 1 - y) / (0.08 * n), k = e >= 1 ? 1 : 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, e));
      out[Math.round(y + oy) * n + Math.round(x + ox)] = flat.data[y * flat.w + x] * k;
    }
  }
  return { im: { data: out, w: n, h: n }, m };
}

function logPolar(im, n, angles, radii) {
  const re = Float64Array.from(im.data), ii = new Float64Array(n * n);
  fft2(re, ii, n);
  const mag = { data: new Float32Array(n * n), w: n, h: n };
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) mag.data[((y + n / 2) % n) * n + ((x + n / 2) % n)] = Math.log1p(Math.hypot(re[y * n + x], ii[y * n + x]));
  const out = new Float32Array(angles * radii), lo = Math.log(n / 32), hi = Math.log(n / 2 - 2);
  for (let a = 0; a < angles; a++) {
    const t = (a / angles) * Math.PI, c = Math.cos(t), s = Math.sin(t);
    for (let r = 0; r < radii; r++) { const q = Math.exp(lo + ((hi - lo) * r) / radii); out[a * radii + r] = sample(mag, n / 2 + q * c, n / 2 + q * s); }
  }
  // trừ trung bình theo bán kính để phổ không bị vùng tần số thấp chi phối
  for (let r = 0; r < radii; r++) {
    let m = 0;
    for (let a = 0; a < angles; a++) m += out[a * radii + r] / angles;
    const k = 0.5 - 0.5 * Math.cos((2 * Math.PI * r) / radii);
    for (let a = 0; a < angles; a++) out[a * radii + r] = (out[a * radii + r] - m) * k;
  }
  return { data: out, step: (hi - lo) / radii };
}

/** Góc xoay, tỉ lệ, độ dời. Trả về ma trận từ ảnh `to` sang ảnh `from`. */
function coarse(from, to, n = 256) {
  const A = centred(from, n, 0.8), B = centred(to, n, 0.8);
  const pa = logPolar(A.im, n, n, n), pb = logPolar(B.im, n, n, n), p = phaseShift(pa.data, pb.data, n);
  let best = null;
  const tryOne = (deg, scale) => {
    const c = Math.cos(deg) * scale, s = Math.sin(deg) * scale, h = n / 2;
    const m = [c, s, h - c * h - s * h, -s, c, h + s * h - c * h, 0, 0, 1]; // khung B về khung A
    const turned = warp(A.im, m, n, n), t = phaseShift(turned.data, B.im.data, n);
    if (!best || t.peak > best.peak) best = { peak: t.peak, m: mul(m, [1, 0, -t.dx, 0, 1, -t.dy, 0, 0, 1]) };
  };
  const theta = (p.dy / n) * Math.PI, k = Math.exp(p.dx * pa.step);
  for (const flip of [0, Math.PI]) for (const s of [k, 1]) tryOne(theta + flip, s);
  for (const q of [0, 1, 2, 3]) tryOne((q * Math.PI) / 2, 1); // bo thường được đặt thẳng, thử thêm bốn hướng
  return { m: mul(mul(A.m, best.m), invert(B.m)), peak: best.peak };
}

function solve(H, g, n) {
  const a = Array.from({ length: n }, (_, i) => [...H.slice(i * n, i * n + n), g[i]]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(a[r][i]) > Math.abs(a[p][i])) p = r;
    [a[i], a[p]] = [a[p], a[i]];
    if (Math.abs(a[i][i]) < 1e-12) return null;
    for (let r = 0; r < n; r++) if (r !== i) { const f = a[r][i] / a[i][i]; for (let c = i; c <= n; c++) a[r][c] -= f * a[i][c]; }
  }
  return a.map((r, i) => r[n] / r[i]);
}

/** Gauss-Newton trên ảnh đã làm phẳng nền; trọng số Tukey bỏ qua điểm khác biệt lớn. */
function refine(from, to, m, params, rounds) {
  const { w, h } = to, step = Math.max(1, Math.floor(Math.sqrt((w * h) / 60000)));
  const cx = w / 2, cy = h / 2, r = Math.max(w, h) / 2;
  const N = [1 / r, 0, -cx / r, 0, 1 / r, -cy / r, 0, 0, 1]; // chuẩn hóa tọa độ để hệ phương trình ổn định
  let P = mul(m, invert(N)), last = Infinity;
  for (let it = 0; it < rounds; it++) {
    const res = [], rows = [];
    for (let y = 1; y < h - 1; y += step) {
      for (let x = 1; x < w - 1; x += step) {
        const X = (x - cx) / r, Y = (y - cy) / r, q = P[6] * X + P[7] * Y + 1, u = (P[0] * X + P[1] * Y + P[2]) / q, v = (P[3] * X + P[4] * Y + P[5]) / q;
        if (u < 2 || v < 2 || u > from.w - 3 || v > from.h - 3) continue;
        const gx = (sample(from, u + 1, v) - sample(from, u - 1, v)) / 2, gy = (sample(from, u, v + 1) - sample(from, u, v - 1)) / 2;
        res.push(to.data[y * w + x] - sample(from, u, v));
        rows.push([gx * X / q, gx * Y / q, gx / q, gy * X / q, gy * Y / q, gy / q, -(gx * u + gy * v) * X / q, -(gx * u + gy * v) * Y / q]);
      }
    }
    if (res.length < 200) return null;
    const abs = res.map(Math.abs).sort((a, b) => a - b), k = 4.7 * Math.max(0.05, abs[abs.length >> 1] * 1.48);
    const H = new Float64Array(params * params), g = new Float64Array(params);
    for (let i = 0; i < res.length; i++) {
      const t = res[i] / k;
      if (Math.abs(t) >= 1) continue;
      const wt = (1 - t * t) ** 2, J = rows[i];
      for (let a = 0; a < params; a++) { g[a] += wt * J[a] * res[i]; for (let b = a; b < params; b++) H[a * params + b] += wt * J[a] * J[b]; }
    }
    for (let a = 0; a < params; a++) { for (let b = 0; b < a; b++) H[a * params + b] = H[b * params + a]; H[a * params + a] *= 1.0001; }
    const d = solve(H, g, params);
    if (!d) return null;
    for (let a = 0; a < params; a++) P[a] += d[a];
    const move = Math.max(...d.slice(0, 6).map(Math.abs));
    if (move < 0.01 || (it > 4 && move > last * 1.5)) break;
    last = move;
  }
  return mul(P, N);
}

function correlation(a, b, mask) {
  let sa = 0, sb = 0, n = 0;
  for (let i = 0; i < a.length; i++) if (mask[i]) { sa += a[i]; sb += b[i]; n++; }
  sa /= n; sb /= n;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) if (mask[i]) { const x = a[i] - sa, y = b[i] - sb; ab += x * y; aa += x * x; bb += y * y; }
  return ab / Math.sqrt(aa * bb + 1e-9);
}

/**
 * Khớp ảnh `from` vào khung của ảnh `to`.
 * `m` đưa tọa độ trên `to` về `from`; `match` từ 0 đến 1 cho biết hai ảnh khớp tới đâu.
 */
export function align(from, to) {
  const start = coarse(from, to);
  let m = start.m;
  for (const [size, params, rounds] of [[160, 6, 14], [320, 6, 12], [640, 8, 12]]) {
    const f = Math.min(1, size / Math.max(from.w, from.h)), t = Math.min(1, size / Math.max(to.w, to.h));
    const a = resize(from, Math.round(from.w * f), Math.round(from.h * f)), b = resize(to, Math.round(to.w * t), Math.round(to.h * t));
    const r = Math.round(size / 20), blur = size > 400 ? 1 : 2;
    const S = [a.w / from.w, 0, 0, 0, a.h / from.h, 0, 0, 0, 1], T = [b.w / to.w, 0, 0, 0, b.h / to.h, 0, 0, 0, 1];
    const fine = refine(flatten(boxBlur(a, blur), r), flatten(boxBlur(b, blur), r), mul(mul(S, m), invert(T)), params, rounds);
    if (fine) m = mul(mul(invert(S), fine), T);
  }
  const s = Math.min(1, 480 / Math.max(to.w, to.h)), w = Math.round(to.w * s), h = Math.round(to.h * s);
  const small = resize(to, w, h), moved = warp(from, mul(m, [1 / s, 0, 0, 0, 1 / s, 0, 0, 0, 1]), w, h, -1);
  const mask = moved.data.map((v) => (v >= 0 ? 1 : 0)), fixed = { ...moved, data: moved.data.map((v) => Math.max(v, 0)) };
  return { m, match: Math.max(0, correlation(flatten(fixed, 24).data, flatten(small, 24).data, mask)) };
}

/* ---------- Tìm chỗ khác ---------- */

const CHANNELS = {
  light: (r, g, b) => (0.299 * r + 0.587 * g + 0.114 * b) / 255,
  red: (r, g, b) => (r - g) / (r + g + b + 30) + 0.5, // đỏ so với lục: đồng trần trên nền vàng, không sợ lóa sáng
  blue: (r, g, b) => (b - (r + g) / 2) / (r + g + b + 30) + 0.5,
};

function plane({ rgba, width, height }, name) {
  const f = CHANNELS[name], d = new Float32Array(width * height);
  for (let i = 0, p = 0; i < d.length; i++, p += 4) d[i] = f(rgba[p], rgba[p + 1], rgba[p + 2]);
  return { data: d, w: width, h: height };
}

/** Ngưỡng Otsu: trung bình hai nhóm và mức tách bạch từ 0 đến 1. */
export function otsu(data) {
  let lo = Infinity, hi = -Infinity;
  for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const bins = 256, hist = new Float64Array(bins), k = (bins - 1) / (hi - lo + 1e-9);
  for (const v of data) hist[Math.round((v - lo) * k)]++;
  let all = 0, sq = 0;
  hist.forEach((c, i) => { all += c * i; sq += c * i * i; });
  const n = data.length, total = sq / n - (all / n) ** 2;
  let c0 = 0, s0 = 0, best = -1, at = [0, 1];
  for (let i = 0; i < bins - 1; i++) {
    c0 += hist[i]; s0 += hist[i] * i;
    if (!c0 || c0 === n) continue;
    const m0 = s0 / c0, m1 = (all - s0) / (n - c0), v = (c0 / n) * (1 - c0 / n) * (m0 - m1) ** 2;
    if (v > best) { best = v; at = [m0, m1]; }
  }
  return { low: lo + at[0] / k, high: lo + at[1] / k, split: best / (total + 1e-9) };
}

/** Bản đồ đồng 0..1: dưới trung bình nhóm thấp là 0, trên trung bình nhóm cao là 1. */
function copper(im, blur) {
  const b = boxBlur(im, blur), { low, high } = otsu(b.data), span = high - low;
  return { ...b, data: b.data.map((v) => Math.min(1, Math.max(0, ((v - low) / span - 0.2) / 0.6))) };
}

/** Độ tương phản cục bộ (phân vị 5 đến 95, sau khi trừ nền) của một kênh. */
function contrast(im) {
  const b = boxBlur(im, 1), m = boxBlur(b, Math.round(Math.max(im.w, im.h) / 24)).data;
  const high = b.data.map((v, i) => v - m[i]), q = Float32Array.from(high).sort();
  const grain = Float32Array.from(im.data, (v, i) => Math.abs(v - b.data[i])).sort()[im.data.length >> 1];
  return { span: q[Math.floor(q.length * 0.95)] - q[Math.floor(q.length * 0.05)], grain: Math.max(grain, 5e-4), split: otsu(high).split };
}

/** Kênh màu có đường mạch nổi rõ nhất so với độ nhiễu của ảnh. */
export function pickChannel(im) {
  let best = null;
  for (const name of Object.keys(CHANNELS)) {
    const c = contrast(plane(im, name)), clear = c.span / c.grain;
    if (c.span > 0.04 && (!best || clear > best.clear)) best = { name, clear, solid: c.split > 0.79 };
  }
  return best ?? { name: "light", clear: 0, solid: false };
}

/** Đưa `ref` về cùng độ sáng, độ tương phản với `img` theo từng vùng, rồi chia cả hai cho độ tương phản chung. */
function harmonise(ref, img, mask) {
  const { w, h } = img, r = Math.round(Math.max(w, h) / 24), a = boxBlur(ref, 1), b = boxBlur(img, 1);
  const ma = boxBlur(a, r).data, mb = boxBlur(b, r).data;
  const va = boxBlur({ ...a, data: a.data.map((v) => v * v) }, r).data, vb = boxBlur({ ...b, data: b.data.map((v) => v * v) }, r).data;
  const sorted = Float32Array.from(b.data.filter((_, i) => mask[i] && i % 7 === 0)).sort();
  const span = Math.max(0.08, sorted[Math.floor(sorted.length * 0.95)] - sorted[Math.floor(sorted.length * 0.05)]);
  const fitted = new Float32Array(w * h);
  for (let i = 0; i < fitted.length; i++) {
    const sa = Math.sqrt(Math.max(va[i] - ma[i] ** 2, 0)), sb = Math.sqrt(Math.max(vb[i] - mb[i] ** 2, 0));
    fitted[i] = ((a.data[i] - ma[i]) * Math.min(2.5, Math.max(0.4, (sb + 0.01) / (sa + 0.01))) + mb[i]) / span;
  }
  return [{ data: fitted, w, h }, { data: b.data.map((v) => v / span), w, h }];
}

/**
 * So hai bản đồ cùng khung. `slack`: số pixel được phép lệch. `level`: khác từ mức này (0..1) mới tính là lỗi.
 */
export function difference(ref, img, mask, { slack = 2, level = 0.3 } = {}) {
  const { w, h } = img, d = new Float32Array(w * h);
  const hi = extreme(ref, slack, 1), lo = extreme(ref, slack, -1), hi2 = extreme(img, slack, 1), lo2 = extreme(img, slack, -1);
  for (let i = 0; i < d.length; i++) {
    if (mask[i]) d[i] = Math.max(img.data[i] - hi[i], lo[i] - img.data[i], ref.data[i] - hi2[i], lo2[i] - ref.data[i], 0);
  }
  return { map: { data: d, w, h }, spots: spots(boxBlur({ data: d, w, h }, 1), level, Math.max(3, Math.round(Math.max(w, h) / 130))) };
}

/** Gom điểm khác nhau thành từng chỗ; các mảnh cách nhau dưới `join` pixel được gộp. */
function spots(map, level, join) {
  const { data, w, h } = map, grown = extreme({ data: data.map((v) => (v > level ? 1 : 0)), w, h }, join, 1);
  const seen = new Uint8Array(w * h), out = [];
  for (let s = 0; s < w * h; s++) {
    if (!grown[s] || seen[s]) continue;
    const stack = [s];
    seen[s] = 1;
    const k = { x1: w, y1: h, x2: 0, y2: 0, area: 0, peak: 0 };
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = (i / w) | 0;
      if (data[i] > level) {
        k.area++; k.peak = Math.max(k.peak, data[i]);
        k.x1 = Math.min(k.x1, x); k.y1 = Math.min(k.y1, y); k.x2 = Math.max(k.x2, x + 1); k.y2 = Math.max(k.y2, y + 1);
      }
      for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) if (j >= 0 && grown[j] && !seen[j]) { seen[j] = 1; stack.push(j); }
    }
    out.push(k);
  }
  return out;
}

/**
 * Toàn bộ quy trình. Vào: hai ảnh RGBA. Ra: ma trận khớp, độ khớp, các chỗ khác nhau (tọa độ 0..1 trên ảnh soi).
 */
export function inspect(ref, img, options = {}) {
  // ảnh nhỏ được phóng lên để dung sai nhỏ hơn một pixel của ảnh gốc
  const grow = (im) => { const k = Math.max(1, WORK / Math.max(im.w, im.h)); return k > 1.05 ? resize(im, Math.round(im.w * k), Math.round(im.h * k)) : im; };
  const { m, match } = align(grow(toGray(ref.rgba, ref.width, ref.height)), grow(toGray(img.rgba, img.width, img.height)));
  const { name, solid } = pickChannel(img), a = grow(plane(ref, name)), b = grow(plane(img, name)), { w, h } = b;
  let moved = warp(solid ? copper(a, 1) : a, m, w, h, -1), target = solid ? copper(b, 1) : b;
  const rim = Math.round(Math.max(w, h) / 160), inside = extreme({ data: moved.data.map((v) => (v >= 0 ? 1 : 0)), w, h }, rim, -1);
  for (let i = 0; i < moved.data.length; i++) if (moved.data[i] < 0) moved.data[i] = target.data[i];
  if (!solid) [moved, target] = harmonise(moved, target, inside);
  const set = { slack: solid ? 3 : 2, level: solid ? 0.35 : 0.16, ...options };
  const found = difference(moved, target, inside, set);
  const least = options.least ?? (Math.max(w, h) / 260) ** 2;
  const list = found.spots.filter((s) => s.area >= least)
    .map((s) => ({ x1: s.x1 / w, y1: s.y1 / h, x2: s.x2 / w, y2: s.y2 / h, area: s.area, score: Math.min(1, s.peak) }))
    .sort((a, b) => b.area * b.score - a.area * a.score);
  const S = [a.w / ref.width, 0, 0, 0, a.h / ref.height, 0, 0, 0, 1], T = [w / img.width, 0, 0, 0, h / img.height, 0, 0, 0, 1];
  return { m: mul(mul(invert(S), m), T), match, channel: name, solid, spots: list, map: found.map };
}
