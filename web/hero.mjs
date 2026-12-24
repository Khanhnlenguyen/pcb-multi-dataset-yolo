// Mở đầu: xoay bo mạch mà quên xoay nhãn. Bo được vẽ bằng WebGL để đồng và thiếc bắt sáng theo con trỏ.
import { $, calm, el, picture, svg } from "./ui.mjs";

const GROUND = [157 / 255, 154 / 255, 147 / 255]; // màu bàn chụp trong ảnh gốc
const VERT = "attribute vec2 p; varying vec2 v; void main(){ v = p * vec2(.5, -.5) + .5; gl_Position = vec4(p, 0., 1.); }";
const FRAG = `precision highp float;
varying vec2 v; uniform sampler2D tex; uniform float a, glow; uniform vec2 light; uniform vec3 ground;
vec2 turn(vec2 q, float t){ float c = cos(t), s = sin(t); return vec2(c * q.x + s * q.y, -s * q.x + c * q.y); }
float lum(vec2 q){ return dot(texture2D(tex, q).rgb, vec3(.299, .587, .114)); }
void main(){
  vec2 q = turn(v - .5, a) + .5;
  vec2 far = abs(q - .5);
  float edge = max(far.x, far.y) - .5;
  if (edge > 0.) { gl_FragColor = vec4(ground * (1. - .28 * exp(-edge * 60.)), 1.); return; }
  vec3 base = texture2D(tex, q).rgb;
  float e = 1. / 640.;
  vec2 slope = vec2(lum(q + vec2(e, 0.)) - lum(q - vec2(e, 0.)), lum(q + vec2(0., e)) - lum(q - vec2(0., e)));
  vec3 n = normalize(vec3(-turn(slope, -a) * 3.2, 1.));
  vec3 toLight = vec3(light - v, .22);
  float reach = exp(-dot(toLight.xy, toLight.xy) * 7.) * glow;
  vec3 l = normalize(toLight), h = normalize(l + vec3(0., 0., 1.));
  float tin = smoothstep(.34, .62, lum(q)) * (1. - smoothstep(.12, .3, base.g - base.r));
  float copper = smoothstep(.16, .34, base.g) * (1. - tin);
  float shine = pow(max(dot(n, h), 0.), 26.);
  vec3 c = base * (1. - .16 * glow + reach * (.45 + .9 * max(dot(n, l), 0.)));
  c += reach * shine * (tin * vec3(1., .97, .9) * .75 + copper * vec3(1., .82, .4) * .34);
  gl_FragColor = vec4(c, 1.);
}`;

function painter(canvas) {
  const gl = canvas.getContext("webgl", { preserveDrawingBuffer: true, antialias: false });
  if (!gl) { // máy không có WebGL: vẽ phẳng
    const g = canvas.getContext("2d");
    let img;
    return { load: (i) => { img = i; }, draw: ({ angle }) => {
      const s = canvas.width;
      g.fillStyle = "#9d9a93"; g.fillRect(0, 0, s, s);
      g.save(); g.translate(s / 2, s / 2); g.rotate(angle); g.drawImage(img, -s / 2, -s / 2, s, s); g.restore();
    } };
  }
  const program = gl.createProgram();
  for (const [type, code] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, code); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
    gl.attachShader(program, s);
  }
  gl.linkProgram(program); gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(program, 0, "p");
  gl.vertexAttribPointer(gl.getAttribLocation(program, "p"), 2, gl.FLOAT, false, 0, 0);
  const u = (n) => gl.getUniformLocation(program, n), at = { a: u("a"), light: u("light"), glow: u("glow") };
  gl.uniform3fv(u("ground"), GROUND);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const [k, val] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, val);
  return {
    load: (img) => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img),
    draw: ({ angle, light, glow }) => {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform1f(at.a, angle); gl.uniform2fv(at.light, light); gl.uniform1f(at.glow, glow);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

export async function hero(boards) {
  const canvas = $("board"), brush = painter(canvas), layer = $("board-marks"), dial = $("angle"), follow = $("follow"), zooms = $("zooms");
  const ZOOM = 9, START = 9;
  const state = { angle: 0, glow: 0, light: [0.5, 0.4], aim: [0.5, 0.4], shine: 0 };
  let truth = [], marks = [], cells = [], raf = 0, last = 0, touring = 0;
  canvas.width = canvas.height = Math.min(1120, Math.round(canvas.clientWidth * Math.min(2, devicePixelRatio)) || 900);

  const turn = ([x, y], t) => { const c = Math.cos(t), s = Math.sin(t); return [c * (x - 0.5) - s * (y - 0.5) + 0.5, s * (x - 0.5) + c * (y - 0.5) + 0.5]; };
  function paint() {
    const rad = (state.angle * Math.PI) / 180;
    brush.draw({ angle: rad, light: state.light, glow: state.glow });
    let good = 0;
    truth.forEach((b, i) => {
      const w = b.x2 - b.x1, h = b.y2 - b.y1, centre = [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], real = turn(centre, rad);
      const [x, y] = follow.checked ? real : centre;
      const ox = Math.max(0, w - Math.abs(real[0] - x)), oy = Math.max(0, h - Math.abs(real[1] - y)), hit = (ox * oy) / (2 * w * h - ox * oy) >= 0.5;
      good += hit;
      marks[i].setAttribute("transform", `translate(${(x - centre[0]) * 100} ${(y - centre[1]) * 100})`);
      marks[i].classList.toggle("ok", hit);
      const g = cells[i].getContext("2d"), s = canvas.width / ZOOM;
      g.fillStyle = "#9d9a93"; g.fillRect(0, 0, 160, 160);
      g.drawImage(canvas, x * canvas.width - s / 2, y * canvas.width - s / 2, s, s, 0, 0, 160, 160);
      cells[i].parentElement.classList.toggle("ok", hit);
    });
    const deg = Math.abs(Math.round(state.angle));
    $("verdict").textContent = follow.checked ? "Nhãn xoay theo ảnh: cả năm khung vẫn ở đúng lỗi."
      : good === 5 ? `Xoay ${deg}°: năm khung còn nằm đúng lỗi.` : `Xoay ${deg}°: ${good ? `chỉ ${good} trên 5 khung còn` : "không khung nào còn"} khớp với lỗi.`;
  }
  // chỉ vẽ lại khi có gì đang chuyển động
  function wake() { if (!raf) { last = performance.now(); raf = requestAnimationFrame(step); } }
  function step(now) {
    const k = 1 - Math.exp(-(now - last) / 90);
    last = now;
    state.light = state.light.map((v, i) => v + (state.aim[i] - v) * k);
    state.glow += (state.shine - state.glow) * k * 0.7;
    if (touring) {
      const t = Math.min(1, (now - touring) / 1700), ease = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
      state.angle = START * ease; dial.value = state.angle; state.aim = [0.12 + 0.76 * t, 0.3 + 0.35 * t];
      if (t === 1) { touring = 0; state.shine = 0.35; }
    }
    paint();
    const still = !touring && Math.hypot(state.light[0] - state.aim[0], state.light[1] - state.aim[1]) < 0.002 && Math.abs(state.glow - state.shine) < 0.004;
    raf = still ? 0 : requestAnimationFrame(step);
  }

  async function show(i) {
    const b = boards[i], img = await picture(`samples/${b.upright}.jpg`);
    brush.load(img);
    truth = b.truth;
    layer.replaceChildren();
    marks = truth.map((t) => {
      const g = svg("g", {}, layer), r = { x: t.x1 * 100 - 0.8, y: t.y1 * 100 - 0.8, width: (t.x2 - t.x1) * 100 + 1.6, height: (t.y2 - t.y1) * 100 + 1.6 };
      svg("rect", { ...r, class: "halo" }, g); svg("rect", { ...r, class: "edge" }, g);
      return g;
    });
    cells = truth.map(() => el("canvas", { width: 160, height: 160 }));
    zooms.replaceChildren(...cells.map((c) => el("div", { className: "zoom", ariaHidden: "true" }, c)), $("verdict"));
    [...$("board-key").children].forEach((k, j) => k.setAttribute("aria-pressed", j === i));
    paint();
  }
  boards.forEach((b, i) => {
    const key = el("button", { type: "button", onclick: () => show(i) }, el("img", { src: `samples/${b.upright}.jpg`, alt: `Bo mạch ${i + 1}`, width: 64, height: 64 }));
    $("board-key").append(key);
  });
  dial.oninput = () => { touring = 0; state.angle = Number(dial.value); wake(); };
  follow.onchange = () => { touring = 0; wake(); };
  const box = canvas.parentElement;
  let grab = null;
  box.onpointerdown = (e) => { grab = { x: e.clientX, from: state.angle }; touring = 0; box.setPointerCapture(e.pointerId); };
  box.onpointermove = (e) => {
    const r = canvas.getBoundingClientRect();
    state.aim = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; state.shine = 1;
    if (grab) { state.angle = Math.max(-20, Math.min(20, grab.from + ((e.clientX - grab.x) / r.width) * 40)); dial.value = state.angle; }
    wake();
  };
  box.onpointerup = box.onpointercancel = () => { grab = null; };
  box.onpointerleave = () => { state.shine = 0.35; wake(); };

  await show(0);
  if (calm.matches) { state.angle = START; dial.value = START; paint(); } else setTimeout(() => { state.shine = 1; state.aim = state.light = [0.12, 0.3]; touring = performance.now(); wake(); }, 500);
}
