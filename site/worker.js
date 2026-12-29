// Runs python (Pyodide) with the real autodidax package, away from the page so that it stays responsive.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const RUN = `
import contextlib, io, json, traceback
import numpy as np
import demos

def _call(name, args):
    return json.dumps(getattr(demos, name)(**json.loads(args)), allow_nan=False)

def _run(code):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(code, "<cell>", "exec"), {"__name__": "__main__"})
        except BaseException as e:
            # leave out the frame of this function
            traceback.print_exception(type(e), e, e.__traceback__.tb_next, file=out)
    return out.getvalue()
`;

async function start() {
  const pyodide = await loadPyodide();
  const [, archive, demos] = await Promise.all([
    pyodide.loadPackage("numpy"),
    fetch("autodidax.zip").then((r) => r.arrayBuffer()),
    fetch("demos.py").then((r) => r.text()),
  ]);
  pyodide.unpackArchive(archive, "zip");
  pyodide.FS.writeFile("demos.py", demos);
  await pyodide.runPythonAsync(RUN);
  return pyodide;
}

const ready = start();
ready.then(
  () => postMessage({ ready: true }),
  (e) => postMessage({ failed: String(e) }),
);

onmessage = async ({ data: { id, name, args } }) => {
  try {
    const pyodide = await ready;
    const result = name === "run"
      ? pyodide.globals.get("_run")(args)
      : JSON.parse(pyodide.globals.get("_call")(name, JSON.stringify(args)));
    postMessage({ id, result });
  } catch (e) {
    // the last line of a python traceback is the message
    postMessage({ id, error: String(e.message ?? e).trim().split("\n").pop() });
  }
};
