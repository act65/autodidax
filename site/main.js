const $ = (id) => document.getElementById(id);

// --- python

const worker = new Worker("worker.js", { type: "module" });
const waiting = new Map();
let nextId = 0;

function python(name, args) {
  return new Promise((resolve, reject) => {
    waiting.set(++nextId, { resolve, reject });
    worker.postMessage({ id: nextId, name, args });
  });
}

function failed(message) {
  $("status").textContent = `Python did not start, so the examples don’t run. Reload the page to try again. (${message})`;
  $("status").classList.add("failed");
}

worker.onmessage = ({ data }) => {
  if (data.ready) {
    $("status").textContent = "Python is running. Everything below is live.";
    document.querySelectorAll(".run").forEach((b) => { b.disabled = false; });
  } else if (data.failed) {
    failed(data.failed);
  } else {
    const { resolve, reject } = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error === undefined) resolve(data.result); else reject(new Error(data.error));
  }
};
worker.onerror = (e) => failed(e.message || "the worker could not be loaded");

// For sliders and dragging: one call at a time, and only the most recent one waits.
function latest(call, show, fail = (e) => console.error(e)) {
  let busy = false, next = null;
  return async function update(...args) {
    if (busy) { next = args; return; }
    busy = true;
    try { show(await call(...args), ...args); } catch (e) { fail(e); }
    busy = false;
    if (next) { const a = next; next = null; update(...a); }
  };
}

// --- helpers

function svg(tag, attributes = {}, parent = null, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  if (parent) parent.append(el);
  return el;
}

function table(columns, rows) {
  const el = document.createElement("table");
  const row = (cells, tag, parent) => {
    const tr = document.createElement("tr");
    for (const cell of cells) {
      const td = document.createElement(tag);
      td.textContent = cell;
      if (tag === "th" || typeof cell === "number" || /^[-\d.]/.test(cell)) td.className = tag === "th" ? "" : "number";
      tr.append(td);
    }
    parent.append(tr);
  };
  row(columns, "th", el.createTHead());
  const body = el.createTBody();
  rows.forEach((r) => row(r, "td", body));
  // headers line up with their numbers
  if (rows.length) [...body.rows[0].cells].forEach((td, i) => { el.tHead.rows[0].cells[i].className = td.className; });
  return el;
}

function showTooltip(text, event) {
  const tip = $("tooltip");
  tip.textContent = text;
  tip.hidden = false;
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(event.clientX + 14, innerWidth - width - 8))}px`;
  tip.style.top = `${event.clientY + 18 + height > innerHeight ? event.clientY - height - 12 : event.clientY + 18}px`;
}
const hideTooltip = () => { $("tooltip").hidden = true; };

const short = (v) => (v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(1) : String(+v.toPrecision(4)));
const percent = (v) => `${Math.round(100 * v)}%`;

// --- 1. the graph

const nodes = [
  { x: 45, y: 200, name: "start" }, { x: 180, y: 70, name: "1" }, { x: 170, y: 320, name: "2" },
  { x: 305, y: 195, name: "3" }, { x: 430, y: 65, name: "4" }, { x: 435, y: 325, name: "5" },
  { x: 555, y: 200, name: "end" },
];
const edges = [
  [0, 1, 0.9], [0, 2, 0.95], [1, 3, 0.8], [2, 3, 0.7], [1, 4, 0.6], [2, 5, 0.9],
  [3, 4, 0.9], [3, 5, 0.6], [4, 6, 0.9], [5, 6, 0.85], [3, 6, 0.5],
].map(([from, to, chance], i) => ({ from, to, chance, name: "abcdefghijk"[i], on: true, use: 0 }));
const lengthOf = (e) => Math.hypot(nodes[e.from].x - nodes[e.to].x, nodes[e.from].y - nodes[e.to].y) / 50;
const algebra = () => document.querySelector("input[name=algebra]:checked").value;
const temperature = () => 10 ** +$("temperature").value;

const MEANING = {
  count: {
    label: () => "1", noun: "of the paths use it",
    answer: (a) => (a === null ? "No paths" : a === 1 ? "1 path" : `${a} paths`),
    text: "The usual + and ×, and every arrow is a 1. The gradient gives the fraction of the paths that use an arrow, which is how thick it is.",
  },
  shortest: {
    label: (e) => lengthOf(e).toFixed(1), noun: "gradient",
    answer: (a) => (a === null ? "There is no path" : `The shortest path has length ${a.toFixed(2)}`),
    text: "+ means “take the smallest” and × means “add”. The gradient of the length is 1 for the arrows on the shortest path and 0 for the others. So it is the path!",
  },
  soft: {
    label: (e) => lengthOf(e).toFixed(1), noun: "of the walks use it",
    answer: (a) => (a === null ? "There is no path" : `The soft shortest length is ${a.toFixed(2)}`),
    text: "+ is a smooth version of “take the smallest”. The gradient is the probability that you use an arrow, if longer paths are less likely. When it is cold you always take the shortest path, and when it is hot any path will do.",
  },
  likely: {
    label: (e) => percent(e.chance), noun: "gradient (relative)",
    answer: (a) => (a === null ? "There is no path" : `The safest path works ${(100 * a).toFixed(1)}% of the time`),
    text: "+ means “take the largest” and × is the usual one. Each arrow has a chance to work, and a path needs all of its arrows. Length does not matter here, so dragging changes nothing.",
  },
  exists: {
    label: () => "", noun: "",
    answer: (a) => (a ? "Yes, there is a path" : "No, there is no path"),
    text: "+ means “or” and × means “and”. Remove arrows until the answer changes. True and false have no gradient, so no arrow stands out.",
  },
  list: {
    label: (e) => e.name, noun: "on some path",
    answer: (a) => (a === "0" ? "There is no path" : a),
    text: "Every arrow is a variable, and the program computes a polynomial. Each term is a path. This is the most general answer: put numbers in, and you get back all the other ones.",
  },
};

const graph = $("graph");
svg("title", {}, graph, "Drag the nodes, click on the arrows");
edges.forEach((e) => {
  const g = svg("g", { class: "edge", tabindex: 0, role: "button" }, graph);
  e.el = { g, base: svg("path", { class: "base" }, g), use: svg("path", { class: "use" }, g), head: svg("path", { class: "head" }, g), hit: svg("path", { class: "hit" }, g) };
  const toggle = () => { e.on = !e.on; drawGraph(); solve(algebra()); };
  g.addEventListener("click", toggle);
  g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); toggle(); } });
  g.addEventListener("pointermove", (ev) => {
    const { noun } = MEANING[algebra()];
    const use = ["shortest", "likely"].includes(algebra()) ? e.use.toFixed(2) : percent(e.use);
    showTooltip(`${nodes[e.from].name} → ${nodes[e.to].name}${e.on ? "" : " (removed)"}\nlength ${lengthOf(e).toFixed(2)}, works ${percent(e.chance)}${e.on && noun ? `\n${use} ${noun}` : ""}`, ev);
  });
  g.addEventListener("pointerleave", hideTooltip);
});
// labels go on top of all the arrows
edges.forEach((e) => { const g = svg("g", { class: "edge" }, graph); g.style.pointerEvents = "none"; e.el.labelGroup = g; e.el.label = svg("text", {}, g); });

const RADIUS = 19;
nodes.forEach((n, i) => {
  const terminal = i === 0 || i === nodes.length - 1;
  n.el = svg("g", { class: terminal ? "node terminal" : "node", tabindex: 0, role: "button", "aria-label": `${n.name}, move with the arrow keys` }, graph);
  svg("circle", { r: terminal ? 24 : RADIUS }, n.el);
  svg("text", {}, n.el, n.name);
  const move = (x, y) => { n.x = Math.max(28, Math.min(572, x)); n.y = Math.max(28, Math.min(362, y)); drawGraph(); solve(algebra()); };
  n.el.addEventListener("pointerdown", (ev) => { n.el.setPointerCapture(ev.pointerId); hideTooltip(); });
  n.el.addEventListener("pointermove", (ev) => {
    if (!n.el.hasPointerCapture(ev.pointerId)) return;
    const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(graph.getScreenCTM().inverse());
    move(p.x, p.y);
  });
  n.el.addEventListener("keydown", (ev) => {
    const d = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, -10], ArrowDown: [0, 10] }[ev.key];
    if (d) { ev.preventDefault(); move(n.x + d[0], n.y + d[1]); }
  });
});

function drawGraph() {
  const { label } = MEANING[algebra()];
  nodes.forEach((n) => n.el.setAttribute("transform", `translate(${n.x} ${n.y})`));
  edges.forEach((e) => {
    const a = nodes[e.from], b = nodes[e.to];
    const d = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)), ux = (b.x - a.x) / d, uy = (b.y - a.y) / d;
    const use = e.on ? Math.max(0, Math.min(1, e.use)) : 0;
    const head = 11 + 7 * use, gap = (e.to === nodes.length - 1 ? 24 : RADIUS) + 3;
    const tip = [b.x - ux * gap, b.y - uy * gap], back = [tip[0] - ux * head, tip[1] - uy * head];
    const line = `M${a.x} ${a.y}L${back[0]} ${back[1]}`, w = head * 0.45;
    e.el.base.setAttribute("d", line);
    e.el.hit.setAttribute("d", line);
    e.el.use.setAttribute("d", line);
    e.el.use.setAttribute("stroke-width", use < 0.005 ? 0 : 1.5 + 7.5 * use);
    e.el.head.setAttribute("d", `M${tip[0]} ${tip[1]}L${back[0] - uy * w} ${back[1] + ux * w}L${back[0] + uy * w} ${back[1] - ux * w}Z`);
    e.el.head.setAttribute("class", use < 0.005 ? "head" : "head used");
    e.el.g.setAttribute("class", e.on ? "edge" : "edge cut");
    e.el.g.setAttribute("aria-label", `arrow from ${a.name} to ${b.name}, ${e.on ? "press to remove" : "removed, press to put back"}`);
    e.el.labelGroup.setAttribute("class", e.on ? "edge" : "edge cut");
    e.el.label.textContent = label(e);
    // next to the arrow, on the upper side
    const side = ux < 0 ? -1 : 1, away = 13 + 9 * Math.abs(uy);
    e.el.label.setAttribute("x", a.x + (b.x - a.x) * 0.48 + side * uy * away);
    e.el.label.setAttribute("y", a.y + (b.y - a.y) * 0.48 - side * ux * away);
  });
}

const solve = latest(
  (asked) => python("graph", {
    n: nodes.length, start: 0, end: nodes.length - 1, algebra: asked, temperature: temperature(),
    edges: edges.filter((e) => e.on).map((e) => ({ from: e.from, to: e.to, length: lengthOf(e), chance: e.chance, name: e.name })),
  }).then((result) => ({ ...result, on: edges.filter((e) => e.on) })),
  ({ answer, usage, on }, asked) => {
    if (asked !== algebra()) return;  // the question changed in the meantime
    edges.forEach((e) => { e.use = 0; });
    if (usage) on.forEach((e, i) => { e.use = usage[i]; });
    const meaning = MEANING[algebra()], text = meaning.answer(answer);
    $("answer").textContent = text;
    $("answer").className = algebra() === "list" && answer !== "0" ? "long" : "";
    $("explanation").textContent = meaning.text;
    drawGraph();
    $("edge-table").replaceChildren(table(
      ["Arrow", "Name", "Length", "Works", "Use"],
      edges.map((e) => [`${nodes[e.from].name} → ${nodes[e.to].name}`, e.name, lengthOf(e).toFixed(2), percent(e.chance), !e.on ? "removed" : usage ? e.use.toFixed(2) : "none"]),
    ));
  },
);

function changeAlgebra() {
  $("temperature-row").hidden = algebra() !== "soft";
  $("temperature-value").textContent = temperature().toFixed(2);
  $("explanation").textContent = MEANING[algebra()].text;
  drawGraph();
  solve(algebra());
}
$("algebra").addEventListener("change", changeAlgebra);
$("temperature").addEventListener("input", changeAlgebra);

// --- line plots

function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9 * step; t += step) out.push(+t.toPrecision(12));
  return out;
}

let clipId = 0;
function linePlot(container, legend, { xs, series, yDomain, log = false, marker = null, xLabel }) {
  const W = 560, H = 330, left = 48, right = 14, top = 10, bottom = 40;
  const [x0, x1] = [xs[0], xs[xs.length - 1]];
  const f = log ? Math.log10 : (v) => v;
  const [y0, y1] = yDomain.map(f);
  const px = (x) => left + ((x - x0) / (x1 - x0)) * (W - left - right);
  const py = (y) => H - bottom - ((f(y) - y0) / (y1 - y0)) * (H - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": series.map((s) => s.name).join(", ") });

  const yTicks = log ? ticks(Math.ceil(y0), Math.floor(y1), 5).filter(Number.isInteger).map((t) => 10 ** t) : ticks(y0, y1, 5);
  for (const t of yTicks) {
    svg("line", { x1: left, x2: W - right, y1: py(t), y2: py(t), class: !log && t === 0 ? "axis" : "grid" }, root);
    svg("text", { x: left - 8, y: py(t), "text-anchor": "end", "dominant-baseline": "central" }, root, short(t));
  }
  for (const t of ticks(x0, x1, 6)) svg("text", { x: px(t), y: H - bottom + 18, "text-anchor": "middle" }, root, short(t));
  svg("text", { x: (left + W - right) / 2, y: H - 4, "text-anchor": "middle" }, root, xLabel);

  const clip = `clip-${++clipId}`;
  svg("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom }, svg("clipPath", { id: clip }, root));
  const lines = svg("g", { "clip-path": `url(#${clip})` }, root);
  for (const s of series) {
    let d = "", pen = "M";
    s.ys.forEach((y, i) => {
      if (y === null || (log && y <= 0)) { pen = "M"; return; }
      // far away points would only make the browser slow
      const v = log ? y : Math.max(y0 - 10 * (y1 - y0), Math.min(y1 + 10 * (y1 - y0), y));
      d += `${pen}${px(xs[i]).toFixed(1)} ${py(v).toFixed(1)}`;
      pen = "L";
    });
    svg("path", { d, stroke: `var(--series-${s.slot})` }, lines);
  }
  if (marker && marker.y !== null && marker.y >= y0 && marker.y <= y1) {
    svg("circle", { cx: px(marker.x), cy: py(marker.y), r: 6, fill: "var(--series-1)", class: "dot" }, root);
  }

  const cross = svg("line", { y1: top, y2: H - bottom, class: "cross", visibility: "hidden" }, root);
  const hit = svg("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom, fill: "transparent" }, root);
  hit.addEventListener("pointermove", (ev) => {
    const box = hit.getBoundingClientRect(), t = (ev.clientX - box.left) / box.width;
    const i = Math.max(0, Math.min(xs.length - 1, Math.round(t * (xs.length - 1))));
    cross.setAttribute("x1", px(xs[i])); cross.setAttribute("x2", px(xs[i])); cross.setAttribute("visibility", "visible");
    showTooltip([`${xLabel} = ${short(xs[i])}`, ...series.map((s) => `${s.name}: ${s.ys[i] === null ? "undefined" : short(s.ys[i])}`)].join("\n"), ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTooltip(); });
  container.replaceChildren(root);
  legend.replaceChildren(...series.map((s) => {
    const el = document.createElement("span");
    el.textContent = s.name;
    el.style.setProperty("--key", `var(--series-${s.slot})`);
    return el;
  }));
}

// --- 2. the function

const ask = latest(
  (expression, x, order) => python("function", { expression, x, order }),
  (r, expression, x, order) => {
    $("function-error").hidden = true;
    // fit the function and not its Taylor polynomial, which goes everywhere
    const values = [...r.f, ...r.df].filter((v) => v !== null).sort((a, b) => a - b);
    const at = (q) => values[Math.round(q * (values.length - 1))] ?? 0;
    let [lo, hi] = [Math.min(at(0.03), 0), Math.max(at(0.97), 0)];
    if (hi - lo < 1e-9) [lo, hi] = [lo - 1, hi + 1];
    const pad = 0.12 * (hi - lo);
    linePlot($("function-plot"), $("function-legend"), {
      xs: r.xs, xLabel: "x", yDomain: [lo - pad, hi + pad], marker: { x, y: r.y },
      series: [
        { name: "f", ys: r.f, slot: 1 }, { name: "f′, the gradient", ys: r.df, slot: 2 },
        { name: `Taylor polynomial of order ${order}`, ys: r.taylor, slot: 3 },
      ],
    });
    $("function-table").tBodies[0].replaceChildren(...table(["", "", ""], r.rows).tBodies[0].rows);
    $("jaxpr").textContent = r.jaxpr;
  },
  (e) => { $("function-error").textContent = `That did not work: ${e.message}`; $("function-error").hidden = false; },
);
function askFunction() {
  $("x-value").textContent = (+$("x").value).toFixed(2);
  $("order-value").textContent = $("order").value;
  ask($("expression").value, +$("x").value, +$("order").value);
}
$("function-form").addEventListener("input", askFunction);
$("function-form").addEventListener("submit", (e) => e.preventDefault());

// --- 3. low rank

function paint(canvas, values, n, scale) {
  // blue for negative, red for positive, and neutral at 0
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const middle = dark ? [56, 56, 56] : [239, 239, 239], low = [37, 125, 224], high = [236, 70, 71];
  const context = canvas.getContext("2d"), image = context.createImageData(n, n);
  values.forEach((v, i) => {
    const t = Math.min(1, Math.abs(v) / scale), end = v < 0 ? low : high;
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = middle[c] + t * (end[c] - middle[c]);
    image.data[4 * i + 3] = 255;
  });
  context.putImageData(image, 0, 0);
}

const showPicture = latest(
  (program, rank) => python("lowrank_picture", { program, rank }),
  (r, program, rank) => {
    const scale = Math.max(...r.exact.map(Math.abs));
    paint($("exact"), r.exact, r.n, scale);
    paint($("approx"), r.approx, r.n, scale);
    paint($("difference"), r.difference, r.n, scale);
    $("approx-caption").textContent = `Rank ${rank}. Off by ${percent(r.error / r.norm)}, and certainly not by more than ${percent(r.bound / r.norm)}`;
  },
);
const showErrors = latest(
  (program) => python("lowrank_errors", { program }),
  (r) => {
    const positive = [...r.bound, ...r.error].filter((v) => v > 0);
    linePlot($("lowrank-plot"), $("lowrank-legend"), {
      xs: r.rank, xLabel: "rank", log: true, yDomain: [Math.min(...positive) / 1.5, Math.max(...positive) * 1.5],
      series: [{ name: "error", ys: r.error, slot: 1 }, { name: "bound on the error", ys: r.bound, slot: 2 }],
    });
    $("lowrank-table").replaceChildren(table(["Rank", "Error", "Bound"], r.rank.map((k, i) => [k, short(r.error[i]), short(r.bound[i])])));
  },
);
function changeRank() {
  $("rank-value").textContent = $("rank").value;
  showPicture($("program").value, +$("rank").value);
}
$("rank").addEventListener("input", changeRank);
$("program").addEventListener("change", () => { changeRank(); showErrors($("program").value); });
$("lowrank-form").addEventListener("submit", (e) => e.preventDefault());
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", changeRank);

// --- 4. cells

document.querySelectorAll(".cell").forEach((cell) => {
  const [code, button, out] = [cell.querySelector("textarea"), cell.querySelector("button"), cell.querySelector("pre")];
  const run = async () => {
    if (button.disabled) return;
    button.disabled = true;
    button.textContent = "Running";
    try { out.textContent = (await python("run", code.value)) || "(no output)"; } catch (e) { out.textContent = e.message; }
    out.hidden = false;
    button.disabled = false;
    button.textContent = "Run";
  };
  button.addEventListener("click", run);
  code.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });
});

// These wait for python to start
changeAlgebra();
askFunction();
changeRank();
showErrors($("program").value);
