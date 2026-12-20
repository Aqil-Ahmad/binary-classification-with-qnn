"use strict";

const $ = (s) => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const COLOR = { c0: [51, 140, 237], c1: [231, 102, 36], mid: [30, 34, 48] };
const ROLE_COLOR = { core: "#338ced", best: "#e76624", reupload: "#00a888" };
const NOISE = {
  none: { label: "Off", max: 0, help: "Add hardware-like errors and watch the boundary respond" },
  depolarizing: { label: "Depolarizing", max: 0.3, help: "Random errors after each gate: the signal fades but mostly keeps its sign" },
  amplitude_damping: { label: "Amplitude damping", max: 0.3, help: "Qubits relax towards 0, which biases the output towards class 1" },
  readout_asymmetric: { label: "Biased readout", max: 0.3, help: "A true 1 is sometimes read as 0 (2% the other way): the boundary shifts" },
};

const state = {
  data: null, dataset: "circles", model: null, noise: "none", strength: 0, recalibrate: false,
  point: [0.0, 0.62], surface: null, shown: null, anim: 0, token: { surface: 0, predict: 0 }, seed: 1,
};

const current = () => state.data.datasets[state.dataset];
const entry = () => current().models.find((m) => m.id === state.model);
const quantum = () => Boolean(entry().ops);
const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;

async function api(path, params) {
  const res = await fetch(`${path}?${new URLSearchParams(params)}`);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
  return res.json();
}

const query = () => ({ dataset: state.dataset, model: state.model, noise: state.noise, strength: state.strength });

// ---------------------------------------------------------------- decision surface

const canvas = $("#surface");
const ctx = canvas.getContext("2d");
const field = document.createElement("canvas");

function toPixel([x, y], size) {
  const [x0, x1, y0, y1] = current().extent;
  return [(x - x0) / (x1 - x0) * size, (1 - (y - y0) / (y1 - y0)) * size];
}

function colorFor(p, cut) {
  const above = p >= cut;
  const t = Math.pow(Math.min(1, above ? (p - cut) / Math.max(1 - cut, 1e-6) : (cut - p) / Math.max(cut, 1e-6)), 0.75) * 0.88;
  const pole = above ? COLOR.c1 : COLOR.c0;
  return COLOR.mid.map((m, i) => m + (pole[i] - m) * t);
}

function paintField(p, res, cut) {
  field.width = field.height = res;
  const fctx = field.getContext("2d");
  const img = fctx.createImageData(res, res);
  for (let row = 0; row < res; row++) {
    for (let col = 0; col < res; col++) {
      const [r, g, b] = colorFor(p[row * res + col], cut);
      const at = ((res - 1 - row) * res + col) * 4; // the grid's first row is the bottom
      img.data.set([r, g, b, 255], at);
    }
  }
  fctx.putImageData(img, 0, 0);
}

// marching squares: draw the p = cut contour
function contour(p, res, cut, size) {
  const step = size / (res - 1);
  const at = (c, r) => p[r * res + c] - cut;
  const cross = (a, b) => a / (a - b);
  ctx.beginPath();
  for (let r = 0; r < res - 1; r++) {
    for (let c = 0; c < res - 1; c++) {
      const v = [at(c, r), at(c + 1, r), at(c + 1, r + 1), at(c, r + 1)];
      const corner = [[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]];
      const hits = [];
      for (let i = 0; i < 4; i++) {
        const a = v[i], b = v[(i + 1) % 4];
        if ((a > 0) !== (b > 0)) {
          const t = cross(a, b), s = corner[i], e = corner[(i + 1) % 4];
          hits.push([(s[0] + (e[0] - s[0]) * t) * step, size - (s[1] + (e[1] - s[1]) * t) * step]);
        }
      }
      for (let i = 0; i + 1 < hits.length; i += 2) {
        ctx.moveTo(...hits[i]);
        ctx.lineTo(...hits[i + 1]);
      }
    }
  }
  ctx.stroke();
}

function draw() {
  const s = state.shown;
  if (!s) return;
  const size = canvas.clientWidth, scale = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(size * scale)) canvas.width = canvas.height = Math.round(size * scale);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  paintField(s.p, s.res, s.cut);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  // sample centres sit on the edges, so crop half a cell on every side
  ctx.drawImage(field, 0.5, 0.5, s.res - 1, s.res - 1, 0, 0, size, size);

  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(255,255,255,.18)";
  ctx.lineWidth = 7;
  contour(s.p, s.res, s.cut, size);
  ctx.strokeStyle = "rgba(255,255,255,.95)";
  ctx.lineWidth = 2;
  contour(s.p, s.res, s.cut, size);

  const r = Math.max(3, size / 150);
  current().points.forEach(([x, y, label], i) => {
    const [px, py] = toPixel([x, y], size);
    const wrong = (state.surface.test_p[i] > state.surface.cut ? 1 : 0) !== label;
    ctx.beginPath();
    if (label) ctx.roundRect(px - r, py - r, 2 * r, 2 * r, 1.5);
    else ctx.arc(px, py, r * 1.08, 0, 2 * Math.PI);
    ctx.fillStyle = label ? "#ff8a45" : "#5aa7ff";
    ctx.strokeStyle = "rgba(7,9,15,.85)";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fill();
    if (wrong) {
      ctx.beginPath();
      ctx.arc(px, py, r + 4, 0, 2 * Math.PI);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  });

  const [px, py] = toPixel(state.point, size);
  ctx.strokeStyle = "rgba(255,255,255,.35)";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 5]);
  ctx.beginPath();
  ctx.moveTo(px, 0); ctx.lineTo(px, size); ctx.moveTo(0, py); ctx.lineTo(size, py);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.shadowColor = "#fff";
  ctx.shadowBlur = 16;
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#fff";
  ctx.beginPath();
  ctx.arc(px, py, 10, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.shadowBlur = 0;
}

function animateTo(target) {
  cancelAnimationFrame(state.anim);
  const from = state.shown;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!from || still || from.res !== target.res) {
    state.shown = { p: target.p, cut: target.cut, res: target.res };
    return draw();
  }
  const start = performance.now();
  const tick = (now) => {
    const t = Math.max(0, Math.min(1, (now - start) / 420)), e = 1 - Math.pow(1 - t, 3);
    state.shown = {
      res: target.res,
      cut: from.cut + (target.cut - from.cut) * e,
      p: target.p.map((v, i) => from.p[i] + (v - from.p[i]) * e),
    };
    draw();
    if (t < 1) state.anim = requestAnimationFrame(tick);
  };
  state.anim = requestAnimationFrame(tick);
}

async function updateSurface() {
  const token = ++state.token.surface;
  $("#busy").classList.add("on");
  const s = await api("/api/surface", { ...query(), recalibrate: state.recalibrate ? 1 : 0, res: 72 });
  if (token !== state.token.surface) return;
  $("#busy").classList.remove("on");
  state.surface = s;
  animateTo(s);
  $("#stat-acc").textContent = pct(s.accuracy);
  $("#stat-signal").textContent = s.signal.toFixed(2);
}

// ---------------------------------------------------------------- prediction panel

let predicting = false, again = false;

async function updatePrediction() {
  if (predicting) { again = true; return; }
  predicting = true;
  try {
    const token = ++state.token.predict;
    const [x1, x2] = state.point;
    const r = await api("/api/predict", { ...query(), x1, x2 });
    if (token === state.token.predict) showPrediction(r);
  } finally {
    predicting = false;
    if (again) { again = false; updatePrediction(); }
  }
}

function showPrediction(r) {
  const cut = state.surface && state.recalibrate ? state.surface.cut : 0.5;
  const klass = r.p > cut ? 1 : 0;
  $("#prob").textContent = r.p.toFixed(3);
  $("#klass").innerHTML = `<i class="dot c${klass}" style="display:inline-block;margin-right:8px"></i>Class ${klass}`;
  $("#meter-fill").style.left = pct(r.p, 2);
  $("#meter-cut").style.left = pct(cut, 2);
  $("#point-label").textContent = `x₁ = ${state.point[0].toFixed(2)}   x₂ = ${state.point[1].toFixed(2)}`;
  $("#ideal-note").textContent = quantum() && state.noise !== "none" && state.strength > 0 ? `noiseless: ${r.ideal.toFixed(3)}` : "";
  state.angles = r.angles;
  drawCircuit();
  drawStates(r.states);
}

function resetCounts() {
  for (const id of ["#n0", "#n1"]) $(id).textContent = "–";
  for (const id of ["#bar0", "#bar1"]) $(id).style.width = "0";
}

async function measure() {
  const button = $("#run");
  button.disabled = true;
  try {
    const [x1, x2] = state.point;
    const r = await api("/api/shots", { ...query(), x1, x2, shots: $("#shots").value, seed: state.seed++ });
    const start = performance.now();
    const tick = (now) => {
      const t = Math.max(0, Math.min(1, (now - start) / 700)), e = 1 - Math.pow(1 - t, 3);
      for (const k of [0, 1]) {
        const n = r[`class${k}`];
        $(`#n${k}`).textContent = Math.round(n * e);
        $(`#bar${k}`).style.width = pct((n / r.shots) * e, 2);
      }
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------- circuit and state

function el(parent, tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function drawCircuit() {
  const m = entry(), svg = $("#circuit");
  $("#circuit-card").hidden = !m.ops;
  if (!m.ops) return;
  const busy = new Array(m.qubits).fill(0);
  const placed = m.ops.map((op) => {
    const qs = op.gate === "cx" ? [op.control, op.target] : [op.qubit];
    const lo = Math.min(...qs), hi = Math.max(...qs);
    let col = 0;
    for (let q = lo; q <= hi; q++) col = Math.max(col, busy[q]);
    for (let q = lo; q <= hi; q++) busy[q] = col + 1;
    return { ...op, col };
  });
  const cols = Math.max(...busy), W = 56, H = 60, left = 56;
  const width = left + cols * W + 70, height = m.qubits * H + 8;
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
  svg.replaceChildren();
  const defs = el(svg, "defs");
  const grad = el(defs, "linearGradient", { id: "enc", x1: 0, y1: 0, x2: 1, y2: 1 });
  el(grad, "stop", { offset: 0, "stop-color": "#4f9bff" });
  el(grad, "stop", { offset: 1, "stop-color": "#9887ef" });
  const y = (q) => q * H + H / 2 + 4;
  const x = (c) => left + c * W + W / 2;
  for (let q = 0; q < m.qubits; q++) {
    el(svg, "text", { x: 4, y: y(q) + 5, fill: "#949bb0", "font-size": 13, "font-family": "ui-monospace, Menlo" }, `q${q} |0⟩`);
    el(svg, "line", { x1: left - 4, y1: y(q), x2: width - 56, y2: y(q), stroke: "rgba(255,255,255,.16)" });
  }
  for (const op of placed) {
    const cx = x(op.col);
    if (op.gate === "cx") {
      el(svg, "line", { x1: cx, y1: y(op.control), x2: cx, y2: y(op.target) + (op.target < op.control ? -10 : 10), stroke: "#9fb4ff", "stroke-width": 1.6 });
      el(svg, "circle", { cx, cy: y(op.control), r: 4.5, fill: "#9fb4ff" });
      el(svg, "circle", { cx, cy: y(op.target), r: 10, fill: "#151a28", stroke: "#9fb4ff", "stroke-width": 1.6 });
      el(svg, "path", { d: `M${cx - 10} ${y(op.target)}h20M${cx} ${y(op.target) - 10}v20`, stroke: "#9fb4ff", "stroke-width": 1.6 });
      continue;
    }
    const enc = op.source === "x";
    const angle = enc ? state.angles?.[op.index] : m.theta[op.index];
    const g = el(svg, "g");
    el(g, "rect", { x: cx - 23, y: y(op.qubit) - 20, width: 46, height: 40, rx: 9, fill: enc ? "url(#enc)" : "#1b2133", stroke: enc ? "none" : "rgba(255,255,255,.16)" });
    el(g, "text", { x: cx, y: y(op.qubit) - 3, "text-anchor": "middle", fill: "#fff", "font-size": 12, "font-weight": 600 }, op.gate === "ry" ? "RY" : "RZ");
    el(g, "text", { x: cx, y: y(op.qubit) + 12, "text-anchor": "middle", fill: enc ? "#eef1ff" : "#8b93aa", "font-size": 10 }, angle === undefined ? "" : angle.toFixed(2));
    el(g, "title", {}, enc ? `Encodes x${op.index + 1} as a rotation angle (radians)` : `Trained parameter θ${op.index}`);
  }
  const mx = width - 38;
  el(svg, "rect", { x: mx - 18, y: y(0) - 18, width: 36, height: 36, rx: 9, fill: "#1b2133", stroke: "#fff", "stroke-opacity": 0.5 });
  el(svg, "path", { d: `M${mx - 10} ${y(0) + 6}a10 10 0 0 1 20 0M${mx} ${y(0) + 6}l7 -12`, fill: "none", stroke: "#fff", "stroke-width": 1.6, "stroke-linecap": "round" });
  $("#circuit-note").textContent = `${m.qubits} qubits · ${m.layers} layers · depth ${m.depth} · ${m.cnots} CNOTs · only q0 is measured`;
}

function drawStates(probs) {
  $("#states-wrap").hidden = !probs;
  if (!probs) return;
  const n = Math.log2(probs.length), top = Math.max(...probs, 1e-9), box = $("#states");
  if (box.children.length !== probs.length) {
    box.replaceChildren(...probs.map((_, i) => {
      const d = document.createElement("div");
      d.innerHTML = `<span><i style="background:var(--c${i & 1 ? 0 : 1})"></i></span><code>|${i.toString(2).padStart(n, "0")}⟩</code><b></b>`;
      return d;
    }));
  }
  probs.forEach((p, i) => {
    box.children[i].querySelector("i").style.height = `${(p / top) * 58}px`;
    box.children[i].querySelector("b").textContent = pct(p, 0);
  });
}

// ---------------------------------------------------------------- charts

const tip = $("#tooltip");

function lineChart(svg, { series, xLabel, yDomain, xDomain, fmtX, fmtY, marker, xTicks }) {
  const W = svg.clientWidth || 360, H = svg.clientHeight || 220, pad = { l: 40, r: 12, t: 8, b: 30 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const sx = (v) => pad.l + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * (W - pad.l - pad.r);
  const sy = (v) => pad.t + (1 - (v - yDomain[0]) / (yDomain[1] - yDomain[0])) * (H - pad.t - pad.b);
  for (let i = 0; i <= 4; i++) {
    const v = yDomain[0] + (i / 4) * (yDomain[1] - yDomain[0]);
    el(svg, "line", { x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v), class: "grid" });
    el(svg, "text", { x: pad.l - 8, y: sy(v) + 3.5, "text-anchor": "end" }, fmtY(v));
  }
  for (const v of xTicks) el(svg, "text", { x: sx(v), y: H - 16, "text-anchor": "middle" }, fmtX(v));
  el(svg, "text", { x: (W + pad.l) / 2, y: H - 2, "text-anchor": "middle" }, xLabel);
  if (marker !== undefined) el(svg, "line", { x1: sx(marker), x2: sx(marker), y1: pad.t, y2: H - pad.b, stroke: "rgba(255,255,255,.5)", "stroke-dasharray": "4 4" });
  for (const s of series) {
    el(svg, "path", { d: s.points.map(([a, b], i) => `${i ? "L" : "M"}${sx(a)} ${sy(b)}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": s.dash || "none" });
    if (s.dots) for (const [a, b] of s.points) el(svg, "circle", { cx: sx(a), cy: sy(b), r: 4, fill: s.color, stroke: "#121622", "stroke-width": 2 });
  }
  const cross = el(svg, "line", { y1: pad.t, y2: H - pad.b, stroke: "rgba(255,255,255,.25)", visibility: "hidden" });
  const hit = el(svg, "rect", { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: "transparent" });
  hit.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect();
    const xv = xDomain[0] + ((ev.clientX - box.left - pad.l) / (W - pad.l - pad.r)) * (xDomain[1] - xDomain[0]);
    const nearest = series[0].points.reduce((a, b) => (Math.abs(b[0] - xv) < Math.abs(a[0] - xv) ? b : a))[0];
    cross.setAttribute("x1", sx(nearest));
    cross.setAttribute("x2", sx(nearest));
    cross.setAttribute("visibility", "visible");
    tip.innerHTML = `<strong>${xLabel}: ${fmtX(nearest)}</strong>` + series.map((s) => {
      const point = s.points.find((q) => q[0] === nearest);
      return point ? `<div><i class="key" style="background:${s.color}"></i>${s.name}: ${fmtY(point[1], true)}</div>` : "";
    }).join("");
    tip.style.left = `${Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${ev.clientY + 14}px`;
    tip.classList.add("on");
  });
  hit.addEventListener("pointerleave", () => { tip.classList.remove("on"); cross.setAttribute("visibility", "hidden"); });
}

const legend = (node, series) => {
  node.innerHTML = series.map((s) => `<span><i class="key" style="background:${s.color}"></i>${s.name}</span>`).join("");
};

function drawRobustness() {
  const kind = state.noise === "none" ? "readout_asymmetric" : state.noise;
  const series = current().models.filter((m) => m.ops).map((m) => ({
    name: m.label.replace("QNN ", ""), color: ROLE_COLOR[m.role], dots: true,
    points: state.data.noise
      .filter((r) => r.dataset === state.dataset && r.model === m.id && r.kind === kind)
      .map((r) => [r.level, r.accuracy]).sort((a, b) => a[0] - b[0]),
  }));
  const xmax = Math.max(...series[0].points.map((p) => p[0]));
  const lowest = Math.min(...series.flatMap((s) => s.points.map((p) => p[1])));
  $("#robust-note").textContent = `Accuracy vs ${NOISE[kind].label.toLowerCase()} strength, 5 seeds (Aer)`;
  lineChart($("#robust"), {
    series, xLabel: "noise strength", xDomain: [0, xmax], xTicks: [0, xmax / 2, xmax],
    yDomain: [lowest > 0.82 ? 0.8 : 0.5, 1], fmtX: (v) => pct(v, v && v < 0.1 ? 1 : 0),
    fmtY: (v, full) => pct(v, full ? 1 : 0),
    marker: state.noise !== "none" && state.strength <= xmax ? state.strength : undefined,
  });
  legend($("#robust-legend"), series);
}

function drawCurve() {
  const m = entry().history ? entry() : current().models.find((x) => x.role === "best") || current().models[0];
  const points = (key) => m.history[key].map((v, i) => [i + 1, v]);
  const series = [
    { name: "training loss", color: ROLE_COLOR[m.role], points: points("train_loss") },
    { name: "validation loss", color: "#949bb0", points: points("val_loss"), dash: "5 4" },
  ];
  const top = Math.ceil(Math.max(...m.history.val_loss, ...m.history.train_loss) * 5) / 5;
  $("#curve-note").textContent = `${m.label}, Adam with parameter-shift gradients`;
  lineChart($("#curve"), {
    series, xLabel: "epoch", xDomain: [1, 200], xTicks: [1, 50, 100, 150, 200], yDomain: [0, top],
    fmtX: (v) => String(Math.round(v)), fmtY: (v, full) => v.toFixed(full ? 3 : 1),
  });
  legend($("#curve-legend"), series);
}

// ---------------------------------------------------------------- controls

function buildSegmented(node, items, value, onPick) {
  node.replaceChildren(...items.map(([key, label]) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.className = key === value ? "on" : "";
    b.setAttribute("aria-pressed", key === value);
    b.addEventListener("click", () => onPick(key));
    return b;
  }));
}

function buildPanels() {
  buildSegmented($("#datasets"), Object.keys(state.data.datasets).map((k) => [k, k[0].toUpperCase() + k.slice(1)]), state.dataset, (key) => {
    state.dataset = key;
    state.point = key === "circles" ? [0.0, 0.62] : [0.5, 0.2];
    if (!current().models.some((m) => m.id === state.model)) state.model = (current().models.find((m) => m.role === "best") || current().models[0]).id;
    state.shown = null;
    refresh();
  });
  buildSegmented($("#noise-kinds"), Object.entries(NOISE).map(([k, v]) => [k, v.label]), state.noise, (key) => {
    state.noise = key;
    if (key === "none") state.strength = 0;
    else if (!state.strength) state.strength = key === "readout_asymmetric" ? 0.2 : 0.1;
    refresh();
  });
  $("#models").replaceChildren(...current().models.map((m) => {
    const b = document.createElement("button");
    b.className = m.id === state.model ? "on" : "";
    b.setAttribute("aria-pressed", m.id === state.model);
    const detail = m.ops ? `${m.qubits} qubits · ${m.layers} layers · quantum` : "classical baseline";
    b.innerHTML = `<span><b>${m.label}</b><small>${detail}</small></span><em>${pct(m.mean)}</em>`;
    b.addEventListener("click", () => { state.model = m.id; refresh(); });
    return b;
  }));
  $("#leaderboard").replaceChildren(...[...current().models].sort((a, b) => b.mean - a.mean).map((m) => {
    const d = document.createElement("div");
    d.className = `row ${m.ops ? "quantum" : ""} ${m.id === state.model ? "on" : ""}`;
    d.innerHTML = `<div class="top"><span>${m.label}</span><b>${pct(m.mean)} <small>± ${(100 * m.std).toFixed(1)} · ${m.params} params</small></b></div><div class="bar"><i style="width:${pct(m.mean)}"></i></div>`;
    return d;
  }));

  const m = entry(), spec = NOISE[state.noise], slider = $("#strength");
  $("#stat-params").textContent = m.params;
  $("#stat-params-note").textContent = m.ops ? `${m.effective} affect the output` : "weights and biases";
  slider.disabled = !spec.max;
  slider.value = spec.max ? Math.round((state.strength / spec.max) * 100) : 0;
  slider.style.setProperty("--fill", `${slider.value}%`);
  $("#strength-value").textContent = pct(state.strength);
  $("#noise-help").textContent = m.ops ? spec.help : "Classical models are unaffected by quantum noise. Pick a QNN model to see it.";
  $("#measure").hidden = !m.ops;
}

function refresh() {
  buildPanels();
  resetCounts();
  updateSurface().then(updatePrediction);
  drawRobustness();
  drawCurve();
}

function moveProbe(ev) {
  const box = canvas.getBoundingClientRect(), [x0, x1, y0, y1] = current().extent;
  const fx = Math.max(0, Math.min(1, (ev.clientX - box.left) / box.width));
  const fy = Math.max(0, Math.min(1, (ev.clientY - box.top) / box.height));
  state.point = [x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)];
  resetCounts();
  draw();
  updatePrediction();
}

canvas.addEventListener("pointerdown", (ev) => { canvas.setPointerCapture(ev.pointerId); moveProbe(ev); });
canvas.addEventListener("pointermove", (ev) => { if (ev.buttons & 1) moveProbe(ev); });
$("#run").addEventListener("click", measure);
$("#recalibrate").addEventListener("change", (ev) => { state.recalibrate = ev.target.checked; refresh(); });

let pending;
$("#strength").addEventListener("input", (ev) => {
  state.strength = +((ev.target.value / 100) * NOISE[state.noise].max).toFixed(3);
  ev.target.style.setProperty("--fill", `${ev.target.value}%`);
  $("#strength-value").textContent = pct(state.strength);
  clearTimeout(pending);
  pending = setTimeout(refresh, 90);
});

let resizing;
addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => { draw(); drawRobustness(); drawCurve(); }, 120);
});

api("/api/bootstrap", {}).then((data) => {
  state.data = data;
  state.model = (current().models.find((m) => m.role === "best") || current().models[0]).id;
  refresh();
}).catch((error) => { $("#noise-help").textContent = `Could not load the results: ${error.message}`; });
