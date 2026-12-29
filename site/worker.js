// Runs python (Pyodide) with the real autodidax package, away from the page so that it stays responsive.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

async function start() {
  const pyodide = await loadPyodide();
  const [, archive, playground] = await Promise.all([
    pyodide.loadPackage("numpy"),
    fetch("autodidax.zip").then((r) => r.arrayBuffer()),
    fetch("playground.py").then((r) => r.text()),
  ]);
  pyodide.unpackArchive(archive, "zip");
  pyodide.FS.writeFile("playground.py", playground);
  return pyodide.runPythonAsync(`
import json, playground
lambda args: json.dumps(playground.interpret(**json.loads(args)), allow_nan=False)
`);
}

const ready = start();
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ failed: String(e) }));

onmessage = async ({ data: { id, args } }) => {
  const interpret = await ready;
  try {
    postMessage({ id, result: JSON.parse(interpret(JSON.stringify(args))) });
  } catch (e) {
    // the last line of a python traceback is the message
    postMessage({ id, result: { error: String(e.message ?? e).trim().split("\n").pop() } });
  }
};
