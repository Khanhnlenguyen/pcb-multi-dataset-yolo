import * as ort from "./vendor/ort.wasm.bundle.min.mjs";
import { detect, WINDOW } from "./detector.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const sessions = new Map();

async function download(url, report) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Không tải được mô hình (${res.status})`);
  const total = Number(res.headers.get("x-model-bytes") || res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    report(total ? Math.min(got / total, 1) : 0);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

function session(name, report) {
  if (!sessions.has(name)) {
    const made = download(new URL(`./models/${name}.onnx`, import.meta.url), report)
      .then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
    made.catch(() => sessions.delete(name));
    sessions.set(name, made);
  }
  return sessions.get(name);
}

// Mỗi lần chỉ chạy một việc, để hai lượt quét không tranh nhau bộ xử lý.
let queue = Promise.resolve();
self.onmessage = ({ data }) => { queue = queue.then(() => handle(data)); };

const calibration = fetch(new URL("./models/calibration.json", import.meta.url)).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));

async function handle({ id, model, rgba, width, height, conf, careful }) {
  const post = (m) => self.postMessage({ id, ...m });
  try {
    const s = await session(model, (p) => post({ type: "load", p }));
    const input = s.inputNames[0];
    const output = s.outputNames[0];
    const t0 = performance.now();
    const found = await detect({
      rgba, width, height, conf, careful, thresholds: (await calibration)[model]?.[careful ? "careful" : "fast"],
      run: async (tensor) => {
        const r = await s.run({ [input]: new ort.Tensor("float32", tensor, [1, 3, WINDOW, WINDOW]) });
        return { data: r[output].data, dims: r[output].dims };
      },
      onWindow: (p, at, seen) => post({ type: "scan", p, at, seen }),
    });
    post({ type: "done", found, ms: performance.now() - t0 });
  } catch (e) {
    post({ type: "error", message: e.message });
  }
}
