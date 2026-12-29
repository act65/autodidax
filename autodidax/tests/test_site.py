"""The code on the site is real code. So run it."""
import contextlib
import importlib.util
import io
import itertools as it
import json
import pathlib
import zipfile

import numpy as np
import pytest

SITE = pathlib.Path(__file__).parents[2] / "site"
if not SITE.exists(): pytest.skip("the site is not part of the package", allow_module_level=True)

def load(name):
    spec = importlib.util.spec_from_file_location(name, SITE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
demos, build = load("demos"), load("build")

def run(path):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        exec(compile(path.read_text(), str(path), "exec"), {"__name__": "__main__"})
    return out.getvalue()

EXPECTED = {
    "1_taylor": "[1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]",
    "2_units": "force  -39.400000000000006 kg m s^-2",
    "3_same": "f = g? True\nf = h? False",
    "4_analysis": "x A x + x    is quadratic",
    "5_jaxpr": "sin a",
}

@pytest.mark.parametrize("path", sorted((SITE / "cells").glob("*.py")), ids=lambda p: p.stem)
def test_examples(path):
    assert EXPECTED[path.stem] in run(path)

def test_own_interpreter():
    lines = run(SITE / "own_interpreter.py").splitlines()
    assert [int(line.split()[-1]) for line in lines][:2] == [3, 2]

# --- the graph

EDGES = [dict(zip(("from", "to", "length", "chance", "name"), e)) for e in [
    (0, 1, 1., .9, "a"), (0, 2, 2.5, .8, "b"), (1, 2, 1., .5, "c"), (1, 3, 4., .7, "d"), (2, 3, 1., .9, "e")]]
PATHS = [("a", "d"), ("a", "c", "e"), ("b", "e")]

def solve(algebra, edges=EDGES, **kwargs):
    out = demos.graph(4, edges, 0, 3, algebra, **kwargs)
    json.dumps(out)
    return out

def share(weights):
    return [sum(w for w, path in zip(weights, PATHS) if e["name"] in path) / sum(weights) for e in EDGES]

def test_graph():
    of = lambda key: [[e[key] for e in EDGES if e["name"] in path] for path in PATHS]
    lengths, chances = list(map(sum, of("length"))), list(map(np.prod, of("chance")))
    assert solve("count")["answer"] == 3
    np.testing.assert_allclose(solve("count")["usage"], share([1, 1, 1]))
    assert solve("shortest")["answer"] == min(lengths) == 3.
    np.testing.assert_allclose(solve("shortest")["usage"], share([0, 1, 0]))
    weights = np.exp(-np.array(lengths) / 0.7)
    np.testing.assert_allclose(solve("soft", temperature=0.7)["usage"], share(weights))
    assert np.isclose(solve("likely")["answer"], max(chances))
    np.testing.assert_allclose(solve("likely")["usage"], share([0, 0, 1]))
    assert solve("exists")["answer"] is True
    assert solve("list")["answer"] == "a·d + b·e + a·c·e" and solve("list")["n_paths"] == 3

@pytest.mark.parametrize("algebra", ["count", "shortest", "soft", "likely", "exists", "list"])
def test_graph_without_a_path(algebra):
    out = solve(algebra, edges=EDGES[:1])
    assert out["answer"] in (None, False, "0")

# --- the function and the picture

@pytest.mark.parametrize("expression", ["x * sin(x)", "exp(-x**2)", "log(x)", "1 / (1 + x**2)", "3 * x + 1", "min(x, 0) + 1", "2", "x"])
def test_function(expression):
    out = demos.function(expression, 0.5, 5)
    json.dumps(out, allow_nan=False)
    assert len(out["f"]) == len(out["df"]) == len(out["taylor"]) == len(out["xs"])
    # the Taylor polynomial touches f at x
    i = int(np.argmin(np.abs(np.array(out["xs"]) - 0.5)))
    assert np.isclose(out["taylor"][i], out["f"][i])

def test_no_gradient_where_there_is_no_function():
    out = demos.function("log(x)", 1., 3)
    assert all((y is None) == (dy is None) == (x <= 0) for x, y, dy in zip(out["xs"], out["f"], out["df"]))

def test_function_has_no_builtins():
    with pytest.raises(NameError):
        demos.function("open('x')", 0., 1)

@pytest.mark.parametrize("program", demos.PROGRAMS)
def test_lowrank(program):
    errors = demos.lowrank_errors(program)
    assert all(e <= b + 1e-9 for e, b in zip(errors["error"], errors["bound"]))
    assert errors["bound"][-1] < 0.2 * errors["bound"][0]
    out = demos.lowrank_picture(program, 4)
    json.dumps(out, allow_nan=False)
    assert np.isclose(out["error"], errors["error"][3])

def test_build(tmp_path):
    out = build.build(tmp_path / "site")
    page = (out / "index.html").read_text()
    assert page.count('class="cell"') == len(EXPECTED) + 1 and "<!-- cells" not in page
    names = zipfile.ZipFile(out / "autodidax.zip").namelist()
    assert "autodidax/tools/vjp.py" in names and not any("tests" in n for n in names)
