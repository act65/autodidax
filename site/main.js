const $ = (id) => document.getElementById(id);
const examples = JSON.parse($("examples").textContent);
const code = $("code");

// --- python

const PATIENCE = 15; // seconds, before we assume that the program never stops
let worker, ready, nextId = 0;
const waiting = new Map();

function startPython() {
  worker = new Worker("worker.js", { type: "module" });
  ready = new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.ready) return resolve();
      if (data.failed) return reject(new Error(data.failed));
      waiting.get(data.id)(data.result);
      waiting.delete(data.id);
    };
    worker.onerror = (e) => reject(new Error(e.message || "the worker could not be loaded"));
  });
  ready.catch((e) => fail(`Python did not start. Reload the page to try again. (${e.message})`));
}

async function interpret(args) {
  await ready;
  return new Promise((resolve) => {
    const id = ++nextId;
    const timer = setTimeout(() => {
      worker.terminate();
      waiting.delete(id);
      startPython();
      resolve({ error: `The program ran for more than ${PATIENCE} seconds, so it was stopped.` });
    }, 1000 * PATIENCE);
    waiting.set(id, (result) => { clearTimeout(timer); resolve(result); });
    worker.postMessage({ id, args });
  });
}

// --- the question

const chosen = () => document.querySelector("input[name=interpreter]:checked")?.value;
const temperature = () => +(10 ** +$("temperature").value).toFixed(2);

function question() {
  return {
    code: code.value, interpreter: chosen(), of_gradient: $("of-gradient").checked,
    options: { order: +$("order").value, rank: +$("rank").value, noise: +$("noise").value, algebra: $("algebra").value, temperature: temperature(),
      reach: +$("reach").value, digits: +$("digits").value, format: $("format").value, radius: +$("radius").value, domain: $("domain").value, changes: +$("changes").value, computers: +$("computers").value },
  };
}

// One at a time, and only the most recent question waits.
let busy = false, again = false;
async function update() {
  showOptions();
  if (busy) { again = true; return; }
  busy = true;
  $("result").setAttribute("aria-busy", "true");
  do {
    again = false;
    let result;
    if (!chosen()) result = { answer: "Choose an interpreter." };
    else try { result = await interpret(question()); } catch { break; } // startPython tells what is wrong
    // while something is dragged, show what we have. otherwise only show the answer to this question
    if (!again || dragging) show(result);
  } while (again);
  busy = false;
  $("result").setAttribute("aria-busy", "false");
}

function showOptions() {
  for (const id of ["options", "carries", "explanations"]) $(id).hidden = !chosen();
  document.querySelectorAll("#explanations [data-for], #carries [data-for]").forEach((el) => { el.hidden = el.dataset.for !== chosen(); });
  document.querySelectorAll("#options [data-for]").forEach((el) => {
    el.hidden = el.dataset.for !== chosen() || (el.dataset.algebra && el.dataset.algebra !== $("algebra").value);
    const output = el.querySelector("output"), input = el.querySelector("input");
    if (output) output.textContent = input.id === "temperature" ? temperature().toFixed(2) : input.value;
  });
}

let typing;
code.addEventListener("input", () => { example.code = code.value; example.edited = true; showEdited(); fit(); clearTimeout(typing); typing = setTimeout(update, 400); });
$("options").addEventListener("input", update);

// The box is as high as the program: style.css puts a copy of the text below it, that makes the room.
const fit = () => { $("editor").dataset.code = code.value; };
// If the program is higher than the window, then scroll to the end of it before it sticks.
new ResizeObserver(() => $("program").style.setProperty("--height", `${$("program").offsetHeight}px`)).observe($("program"));

// --- examples. Each one remembers how you changed it.

let example = null;
examples.forEach((e, i) => { e.original = e.code; e.edited = false; e.option = $("example").options[i]; });
const labelOf = (interpreter) => document.querySelector(`input[value=${interpreter}] + span`).textContent;

function openExample(next) {
  example = next;
  code.value = next.code;
  $("example").value = String(examples.indexOf(next));
  $("of-gradient").checked = false;
  fit();
  showEdited();
  update();
}
function showEdited() {
  example.option.textContent = example.title + (example.edited ? " (edited)" : "");
  $("reset").hidden = example.code === example.original;
  showSuitable();
}

// Interpreters that don't suit an example are grey. We don't know about a program
// that somebody wrote, so then all of them can be chosen.
const suits = (interpreter) => example.edited || example.suits.includes(interpreter);
function showSuitable() {
  const inputs = [...document.querySelectorAll("input[name=interpreter]")];
  const dropped = inputs.find((el) => el.checked && !suits(el.value));
  inputs.forEach((el) => { el.disabled = !suits(el.value); });
  if (dropped) dropped.checked = false;
  $("unsuited").replaceChildren(...(dropped ? whereToFind(dropped.value) : inputs.some((el) => el.disabled) ? ["The grey ones don’t suit this example. Click on one to see which examples do."] : []));
}
function whereToFind(interpreter) {
  const open = (e) => {
    const button = html("button", { type: "button", textContent: e.title });
    button.addEventListener("click", () => openExampleFor(interpreter, e));
    return button;
  };
  return [`“${labelOf(interpreter)}” does not suit “${example.title}”. Try it on `, ...examplesFor(interpreter).slice(0, 3).map(open)];
}
// Each example lists what suits it, with the best ones first
function examplesFor(interpreter) {
  const place = (e) => e.suits.indexOf(interpreter);
  return examples.filter((e) => place(e) >= 0).sort((a, b) => place(a) - place(b));
}
const exampleFor = (interpreter) => examplesFor(interpreter)[0];
function openExampleFor(interpreter, next = exampleFor(interpreter)) {
  const input = document.querySelector(`input[name=interpreter][value=${interpreter}]`);
  input.disabled = false;
  input.checked = true;
  openExample(next);
}

$("example").addEventListener("change", () => openExample(examples[$("example").value]));
$("interpreters").addEventListener("change", () => { showSuitable(); update(); });
$("interpreters").addEventListener("click", (ev) => {
  const input = ev.target.closest("label")?.querySelector("input");
  if (input?.disabled) $("unsuited").replaceChildren(...whereToFind(input.value));
});
$("suggestion").addEventListener("click", () => openExampleFor(chosen()));
$("reset").addEventListener("click", () => { example.code = example.original; example.edited = false; openExample(example); });

// Moving something in a figure changes the numbers in the program.
let dragging = false;
function rewrite(pattern, text) {
  if (!pattern.test(code.value)) return false;
  example.code = code.value = code.value.replace(pattern, () => text);
  fit();
  showEdited();
  update();
  return true;
}
const variable = (name) => new RegExp(`^${name} *= *-?[\\d.]+(e-?\\d+)? *$`, "m");
const PLACES = /^places *= *\[[^\]]*\]/m;

function drag(el, move) {
  el.addEventListener("pointerdown", (ev) => {
    el.setPointerCapture(ev.pointerId);
    dragging = true;
    hideTooltip();
    move(ev);
    const stop = () => { dragging = false; el.removeEventListener("pointermove", move); update(); };
    el.addEventListener("pointermove", move);
    el.addEventListener("lostpointercapture", stop, { once: true });
  });
}

// --- helpers

function svg(tag, attributes = {}, parent = null, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  if (parent) parent.append(el);
  return el;
}

function html(tag, attributes = {}, ...children) {
  const el = Object.assign(document.createElement(tag), attributes);
  el.append(...children);
  return el;
}

function table({ columns, rows }) {
  const isNumber = (i) => rows.every((r) => /^(-?[\d.,]+(e[-+]?\d+)?|nan|inf|undefined)$/.test(r[i]));
  const row = (cells, tag) => html("tr", {}, ...cells.map((c, i) => html(tag, { className: isNumber(i) ? "number" : "", textContent: c })));
  return html("table", {}, html("thead", {}, row(columns, "th")), html("tbody", {}, ...rows.map((r) => row(r, "td"))));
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
const short = (v) => (v === null ? "undefined" : v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(1) : String(+v.toPrecision(4)));

// --- figures

function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * (1 - 1e-9));
  const out = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9 * step; t += step) out.push(+t.toPrecision(12) || 0);
  return out;
}

function verticalRange(lines, log) {
  let values = lines.filter((l) => l.fit).flatMap((l) => l.ys).filter((v) => v !== null && (!log || v > 0));
  if (!values.length) return [log ? 0.1 : -1, 1];
  if (log) return [Math.min(...values) / 1.5, Math.max(...values) * 1.5];
  // without the extremes, for functions such as 1 / x
  values.sort((a, b) => a - b);
  const at = (q) => values[Math.round(q * (values.length - 1))];
  let lo = values[0], hi = values[values.length - 1];
  const middle = at(0.95) - at(0.05);
  if (hi - lo > 4 * middle && middle > 0) { lo = at(0.05) - 0.5 * middle; hi = at(0.95) + 0.5 * middle; }
  if (hi - lo < 1e-9 * Math.max(1, Math.abs(hi))) { lo -= 1; hi += 1; }
  const pad = 0.08 * (hi - lo);
  return [lo - pad, hi + pad];
}

let clipId = 0;
function linePlot({ xs, xLabel, lines, marker, band, log = false, bars = false }) {
  const W = 720, H = 340, left = 58, right = 14, top = 10, bottom = 44;
  // a bar needs room on both sides
  const gap = bars ? Math.min(...xs.slice(1).map((x, i) => x - xs[i])) : 0;
  const x0 = xs[0] - gap / 2, x1 = xs[xs.length - 1] + gap / 2, f = log ? Math.log10 : (v) => v;
  const range = bars ? [0, 1.08 * Math.max(...lines[0].ys)] : verticalRange(lines, log), [y0, y1] = range.map(f);
  const px = (x) => left + ((x - x0) / (x1 - x0)) * (W - left - right);
  // far away points would only make the browser slow
  const py = (y) => H - bottom - Math.max(-9, Math.min(9, (f(y) - y0) / (y1 - y0))) * (H - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${lines.map((l) => l.name).join(", ")}, by ${xLabel}` });

  const decades = Math.max(1, Math.ceil((y1 - y0) / 6));
  const yTicks = log
    ? Array.from({ length: Math.floor(y1) - Math.ceil(y0) + 1 }, (_, i) => Math.ceil(y0) + i).filter((t) => t % decades === 0).map((t) => 10 ** t)
    : ticks(y0, y1, 5);
  for (const t of yTicks) {
    svg("line", { x1: left, x2: W - right, y1: py(t), y2: py(t), class: !log && t === 0 ? "axis" : "grid" }, root);
    svg("text", { x: left - 9, y: py(t), "text-anchor": "end", "dominant-baseline": "central" }, root, short(t));
  }
  for (const t of ticks(x0, x1, 6)) svg("text", { x: px(t), y: H - bottom + 18, "text-anchor": "middle" }, root, short(t));
  svg("text", { x: (left + W - right) / 2, y: H - 5, "text-anchor": "middle" }, root, xLabel);

  const clip = `clip-${++clipId}`;
  svg("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom }, svg("clipPath", { id: clip }, root));
  const inside = svg("g", { "clip-path": `url(#${clip})` }, root);
  if (band) {
    const ok = xs.map((_, i) => i).filter((i) => band.low[i] !== null && band.high[i] !== null);
    const point = (ys) => (i) => `${px(xs[i]).toFixed(1)} ${py(ys[i]).toFixed(1)}`;
    if (ok.length) svg("path", { d: `M${[...ok.map(point(band.high)), ...ok.reverse().map(point(band.low))].join("L")}Z`, fill: `var(--series-${band.slot})`, class: "band" }, inside);
  }
  if (bars) lines[0].ys.forEach((y, i) => {
    const width = Math.max(1, Math.min(40, 0.8 * (px(xs[0] + gap) - px(xs[0]))));
    svg("rect", { x: px(xs[i]) - width / 2, y: py(y), width, height: py(0) - py(y), rx: Math.min(3, width / 4), fill: `var(--series-${lines[0].slot})` }, inside);
  });
  else for (const l of lines) {
    let d = "", pen = "M";
    l.ys.forEach((y, i) => {
      if (y === null || (log && y <= 0)) { pen = "M"; return; }
      d += `${pen}${px(xs[i]).toFixed(1)} ${py(y).toFixed(1)}`;
      pen = "L";
    });
    svg("path", { d, stroke: `var(--series-${l.slot})`, class: "curve" }, inside);
  }
  if (marker && marker.y !== null) svg("circle", { cx: px(marker.x), cy: py(marker.y), r: 7, fill: "var(--series-1)", class: "dot" }, inside);

  const cross = svg("line", { y1: top, y2: H - bottom, class: "cross", visibility: "hidden" }, root);
  const movable = marker !== null && variable(xLabel).test(code.value);
  const hit = svg("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom, fill: "transparent", class: movable ? "hit movable" : "hit" }, root);
  const at = (ev) => { const box = hit.getBoundingClientRect(); return Math.max(0, Math.min(1, (ev.clientX - box.left) / box.width)); };
  hit.addEventListener("pointermove", (ev) => {
    if (dragging) return;
    // the values of a die are not always evenly spaced
    const x = x0 + at(ev) * (x1 - x0), i = bars ? xs.reduce((best, v, j) => (Math.abs(v - x) < Math.abs(xs[best] - x) ? j : best), 0) : Math.round(at(ev) * (xs.length - 1));
    cross.setAttribute("x1", px(xs[i])); cross.setAttribute("x2", px(xs[i])); cross.setAttribute("visibility", "visible");
    showTooltip([`${xLabel} = ${short(xs[i])}`, ...lines.map((l) => `${l.name}: ${short(l.ys[i])}`), ...(band ? [`${band.name}: ${short(band.low[i])} to ${short(band.high[i])}`] : [])].join("\n"), ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTooltip(); });

  const key = (name, slot, className = "") => { const el = html("span", { textContent: name, className }); el.style.setProperty("--key", `var(--series-${slot})`); return el; };
  const keys = [...lines.map((l) => key(l.name, l.slot)), ...(band ? [key(band.name, band.slot, "area")] : [])];
  return { figure: html("figure", { className: "plot" }, html("div", { className: "legend" }, ...keys), root), movable: movable && { hit, at, x0, x1, name: xLabel } };
}

const pointTable = ({ xs, xLabel, lines }) => {
  const every = Math.max(1, Math.round(xs.length / 40)), some = xs.map((_, i) => i).filter((i) => i % every === 0);
  return table({ columns: [xLabel, ...lines.map((l) => l.name)], rows: some.map((i) => [short(xs[i]), ...lines.map((l) => short(l.ys[i]))]) });
};

function picture({ name, shape: [rows, columns], values }, scale) {
  // blue for negative, red for positive, and neutral at 0
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const middle = dark ? [56, 56, 56] : [239, 239, 239], low = [37, 125, 224], high = [236, 70, 71];
  const canvas = html("canvas", { width: columns, height: rows });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `${name}, ${rows} by ${columns} numbers`);
  canvas.style.aspectRatio = `${columns} / ${Math.max(rows, columns / 20)}`;
  const context = canvas.getContext("2d"), image = context.createImageData(columns, rows);
  values.forEach((v, i) => {
    const t = Math.min(1, Math.abs(v) / scale), end = v < 0 ? low : high;
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = middle[c] + t * (end[c] - middle[c]);
    image.data[4 * i + 3] = v === null ? 0 : 255;
  });
  context.putImageData(image, 0, 0);
  canvas.addEventListener("pointermove", (ev) => {
    const box = canvas.getBoundingClientRect();
    const i = Math.min(rows - 1, Math.floor(((ev.clientY - box.top) / box.height) * rows)), j = Math.min(columns - 1, Math.floor(((ev.clientX - box.left) / box.width) * columns));
    if (i >= 0 && j >= 0) showTooltip(`${name}[${rows > 1 ? `${i}, ` : ""}${j}]\n${values[i * columns + j] === null ? "infinite or undefined" : short(values[i * columns + j])}`, ev);
  });
  canvas.addEventListener("pointerleave", hideTooltip);
  return html("figure", { className: columns > 5 * rows ? "wide" : "" }, canvas, html("figcaption", { textContent: name }));
}

// The graph stays in the page while it is dragged, so it is drawn again in place.
let graph = null;
function drawGraph({ places, arrows }) {
  const root = graph?.root ?? svg("svg", { viewBox: "0 0 640 380", class: "graph", role: "group", "aria-label": "The graph. To move a circle, drag it or edit places in the program" });
  if (graph && graph.places.length !== places.length) graph = null;
  if (!graph) {
    // fit the places in the figure, once. otherwise the figure would move when you drag
    const [xs, ys] = [0, 1].map((k) => places.map((p) => p[k])), [minX, minY] = [Math.min(...xs), Math.min(...ys)];
    const scale = Math.min(560 / (Math.max(...xs) - minX || 1), 290 / (Math.max(...ys) - minY || 1));
    graph = { root, scale, minX, minY, movable: PLACES.test(code.value) };
  }
  const { scale, minX, minY } = graph;
  graph.places = places.map((p) => [...p]);
  const at = places.map(([x, y]) => [40 + (x - minX) * scale, 340 - (y - minY) * scale]);
  const last = places.length - 1, radius = (i) => (i === 0 || i === last ? 24 : 19);

  graph.edges?.remove();
  const edges = graph.edges = svg("g");
  root.prepend(edges);
  const labels = [];
  for (const arrow of arrows) {
    const [a, b] = [at[arrow.from], at[arrow.to]];
    const d = Math.max(1, Math.hypot(b[0] - a[0], b[1] - a[1])), ux = (b[0] - a[0]) / d, uy = (b[1] - a[1]) / d;
    const use = Math.max(0, Math.min(1, arrow.use ?? 0)), used = use >= 0.005;
    const head = 11 + 7 * use, w = head * 0.45, gap = radius(arrow.to) + 3;
    const tip = [b[0] - ux * gap, b[1] - uy * gap], back = [tip[0] - ux * head, tip[1] - uy * head];
    const path = `M${a}L${back}`, g = svg("g", { class: "edge" }, edges);
    svg("path", { d: path, class: "base" }, g);
    if (used) svg("path", { d: path, class: "use", "stroke-width": 1.5 + 7.5 * use }, g);
    svg("path", { d: `M${tip}L${back[0] - uy * w} ${back[1] + ux * w}L${back[0] + uy * w} ${back[1] - ux * w}Z`, class: used ? "head used" : "head" }, g);
    const hit = svg("path", { d: path, class: "hit" }, g);
    hit.addEventListener("pointermove", (ev) => { if (!dragging) showTooltip(`${arrow.from} → ${arrow.to}\nlength ${arrow.length.toFixed(2)}${arrow.use === null ? "" : `\ngradient ${arrow.use.toFixed(2)}`}`, ev); });
    hit.addEventListener("pointerleave", hideTooltip);
    // next to the arrow, on the upper side
    const side = ux < 0 ? -1 : 1, away = 13 + 9 * Math.abs(uy);
    labels.push([a[0] + (b[0] - a[0]) * 0.48 + side * uy * away, a[1] + (b[1] - a[1]) * 0.48 - side * ux * away, arrow.label]);
  }
  for (const [x, y, label] of labels) svg("text", { x, y, class: "label" }, edges, label);

  graph.nodes ??= places.map((_, i) => {
    const node = svg("g", { class: i === 0 || i === last ? "node terminal" : "node" }, root);
    svg("circle", { r: radius(i) }, node);
    svg("text", {}, node, i === 0 ? "start" : i === last ? "end" : String(i));
    if (graph.movable) drag(node, (ev) => {
      const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(root.getScreenCTM().inverse());
      graph.places[i] = [(Math.max(28, Math.min(612, p.x)) - 40) / scale + minX, (340 - Math.max(28, Math.min(352, p.y))) / scale + minY];
      node.setAttribute("transform", `translate(${40 + (graph.places[i][0] - minX) * scale} ${340 - (graph.places[i][1] - minY) * scale})`);
      const text = graph.places.map((q) => `(${q.map((v) => +v.toFixed(1)).join(", ")})`);
      const lines = [];
      while (text.length) lines.push(text.splice(0, 4).join(", "));
      rewrite(PLACES, `places = [${lines.join(",\n          ")}]`);
    });
    return node;
  });
  graph.nodes.forEach((node, i) => node.setAttribute("transform", `translate(${at[i]})`));
  return root;
}

// --- the answer

function fail(message) {
  $("answer").textContent = message;
  $("answer").className = "error";
}

let plotDrag = null; // the figure that is being dragged stays the one that listens
function show(r) {
  $("call").textContent = r.call ?? "";
  $("note").textContent = r.note ?? "";
  $("listing").hidden = !r.code;
  $("listing").textContent = r.code ?? "";
  $("suggestion").hidden = !(r.error || r.poor) || example === exampleFor(chosen());
  if (chosen()) $("suggestion").textContent = `Open an example for “${labelOf(chosen())}”`;
  $("printed").hidden = !r.printed;
  $("printed").querySelector("pre").textContent = r.printed ?? "";
  if (r.error) fail(r.error); else {
    $("answer").textContent = r.answer;
    $("answer").className = r.answer.length > 60 ? "long" : "";
  }

  // An element that leaves the page can't be dragged anymore. So draw the graph again in its place.
  if (dragging && r.graph && graph && $("figures").contains(graph.root)) { drawGraph(r.graph); return; }

  const figures = [];
  if (r.graph) figures.push(html("figure", {}, drawGraph(r.graph), html("figcaption", { textContent: graph.movable ? "Drag the circles, and see the program change." : "" })));
  else graph = null;
  const plots = (r.plots ?? []).map(linePlot);
  plots.forEach(({ figure, movable }) => {
    figures.push(figure);
    if (movable) figure.append(html("figcaption", { textContent: `Drag in the figure to change ${movable.name}.` }));
  });
  if (r.pictures?.length) {
    // the same colours mean the same numbers
    const scale = Math.max(1e-300, ...r.pictures.flatMap((p) => p.values.map((v) => Math.abs(v ?? 0))));
    figures.push(html("div", { className: "pictures" }, ...r.pictures.map((p) => picture(p, scale))));
  }
  if (dragging && plotDrag) { updateDragged(plots); return; }
  $("figures").replaceChildren(...figures);
  plots.forEach(({ movable }) => { if (movable) makeMovable(movable); });

  const numbers = [];
  if (r.table) numbers.push(html("div", { className: "scroll" }, table(r.table)));
  if (r.plots?.length) numbers.push(html("details", {}, html("summary", { textContent: "Show the numbers" }), html("div", {}, ...r.plots.map(pointTable))));
  if (r.graph) numbers.push(html("details", {}, html("summary", { textContent: "Show the numbers" }), html("div", {}, table({
    columns: ["Arrow", "Length", "Gradient"],
    rows: r.graph.arrows.map((a) => [`${a.from} → ${a.to}`, a.length.toFixed(2), a.use === null ? "none" : a.use.toFixed(2)]),
  }))));
  $("numbers").replaceChildren(...numbers);
  $("carries-table").replaceChildren(...(r.carried ? [
    html("p", {}, ...(r.carried.tracer ? [`This is what f really gets. It is a `, html("code", { textContent: r.carried.tracer }), `, and it carries:`] : [])),
    html("div", { className: "scroll" }, table(r.carried)), html("p", { className: "hint", textContent: r.carried.caption })] : []));
  $("steps").hidden = !r.steps;
  if (r.steps) $("steps-table").replaceChildren(table(r.steps), html("p", { className: "hint", textContent: r.steps.caption }));
}

function makeMovable({ hit, at, x0, x1, name }) {
  drag(hit, (ev) => {
    plotDrag = hit;
    rewrite(variable(name), `${name} = ${(x0 + at(ev) * (x1 - x0)).toFixed(2)}`);
  });
  hit.addEventListener("lostpointercapture", () => { plotDrag = null; });
}

// Replace everything except for the rectangle with the pointer
function updateDragged(plots) {
  const old = [...$("figures").querySelectorAll(".plot svg")];
  plots.forEach(({ figure }, i) => {
    if (!old[i]) return;
    const root = figure.querySelector("svg"), mine = old[i].contains(plotDrag);
    if (!mine) { old[i].replaceChildren(...root.childNodes); return; }
    root.querySelector(".hit").remove();
    [...old[i].childNodes].forEach((el) => { if (el !== plotDrag) el.remove(); });
    plotDrag.before(...root.childNodes);
  });
}

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", update);
startPython();
openExampleFor(examples[0].suits[0], examples[0]);
