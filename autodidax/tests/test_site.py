"""The playground on the site: every interpreter, on every example."""
import functools
import importlib.util
import json
import pathlib
import re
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
playground, build = load("playground"), load("build")

EXAMPLES = {e["title"]: e for e in build.examples()}
OPTIONS = {"order": 4, "rank": 3, "noise": 0.3, "algebra": "MIN_PLUS", "temperature": 1.,
           "reach": 3., "digits": 50, "format": "FLOAT16", "radius": 0.1, "domain": "any", "changes": 1, "computers": 3}

@functools.cache
def interpret(code, interpreter, of_gradient=False, **options):
    out = playground.interpret(EXAMPLES[code]["code"] if code in EXAMPLES else code, interpreter,
                               {**OPTIONS, **options}, of_gradient)
    json.dumps(out, allow_nan=False)
    return out

# The combinations that make no sense. The page explains why, in words.
NOT_FOR = {
    ("Paths in a graph", "gradient"), ("Paths in a graph", "taylor"), ("Paths in a graph", "rounding"), ("Paths in a graph", "ito"),
    ("Paths in a graph", "uncertainty"),
    ("Energy of a spring", "taylor"), ("Energy of a spring", "ito"),
    ("Picture", "gradient"), ("Picture", "taylor"), ("Picture", "ito"),
    # no finite numbers, or no bound
    ("Paths in a graph", "exact"), ("Paths in a graph", "precision"), ("Paths in a graph", "affine"),
    ("Cancellation", "affine"), ("Chaos", "affine"), ("Chaos", "rounding"),
    # a pole, a polynomial of degree 2^60, or more than one number
    *((title, "chebyshev") for title in EXAMPLES if title not in ("Neural network", "Polynomial", "Waves", "Loss of a classifier", "Cancellation")),
    *((title, i) for title in ("Attention", "Spreadsheet") for i in ("gradient", "taylor", "ito")),
    ("Neural network, 64 inputs", "taylor"), ("Neural network, 64 inputs", "ito"),
    *((title, i) for title in ("Dice", "Salaries") for i in ("taylor", "ito")),
    # nothing is random
    *((title, "dice") for title in EXAMPLES if title != "Dice"),
    # sin, exp, a division, or infinite numbers
    *((title, "secret") for title in ("Neural network", "Paths in a graph", "Fibonacci", "Picture", "Waves", "Cancellation", "Newton’s method",
                                      "Loss of a classifier", "Attention")),
    *((title, "same") for title in EXAMPLES if title not in ("Polynomial", "Energy of a spring")),
}

@pytest.mark.parametrize("interpreter", playground.INTERPRETERS)
@pytest.mark.parametrize("title", EXAMPLES)
def test_everything_on_everything(title, interpreter):
    out = interpret(title, interpreter)
    if (title, interpreter) in NOT_FOR:
        assert out["error"] and "Error" not in out["error"]
    elif title == "Energy of a spring" and interpreter == "same":
        assert "error" in out  # its g is a number
    else:
        assert "error" not in out, out["error"]
        assert out["answer"] and out["note"] and out["call"]
        for plot in out.get("plots", []):
            for line in plot["lines"]: assert len(line["ys"]) == len(plot["xs"])

@pytest.mark.parametrize("algebra", playground.ALGEBRAS)
@pytest.mark.parametrize("title", EXAMPLES)
def test_algebras(title, algebra):
    out = interpret(title, "semiring", algebra=algebra)
    # a network is not a polynomial
    assert "error" not in out or title not in ("Paths in a graph", "Polynomial"), out

@pytest.mark.parametrize("title, interpreter", [(t, i) for t, e in EXAMPLES.items() for i in e["suits"]])
def test_suitable_examples(title, interpreter):
    """The page opens these by itself, so they need to show something interesting"""
    out = interpret(title, interpreter)
    assert not out.get("error") and not out.get("poor")
    assert out["steps"] or interpreter in ("same", "program")

# These run, but it would be misleading to offer them
WORKS_BUT_NOT_SHOWN = {
    # numbers for which min and + mean nothing
    ("Energy of a spring", "semiring"), ("Newton’s method", "semiring"), ("Spreadsheet", "semiring"),
    # there are no units in these
    ("Dice", "units"), ("Salaries", "units"),
    # not at all linear at that scale, so the answer is ± 10^17. And these take seconds
    ("Chaos", "uncertainty"), ("Chaos", "ito"),
}

@pytest.mark.parametrize("title", EXAMPLES)
def test_grey_interpreters_have_nothing_to_say(title):
    """The page only offers what suits an example. So nothing that works should be missing"""
    def works(i):
        out = interpret(title, i)
        return not out.get("error") and not out.get("poor")
    missing = {i for i in playground.INTERPRETERS if i not in EXAMPLES[title]["suits"] and works(i)}
    assert missing == {i for t, i in WORKS_BUT_NOT_SHOWN if t == title}

def test_every_interpreter_has_an_example_and_an_explanation():
    assert {i for e in EXAMPLES.values() for i in e["suits"]} == set(playground.INTERPRETERS)
    page = (SITE / "index.html").read_text()
    assert re.findall(r'<article data-for="(\w+)"', page) == list(playground.INTERPRETERS)
    assert re.findall(r'<p class="lift" data-for="(\w+)"', page) == list(playground.INTERPRETERS)

def test_page_has_every_interpreter():
    page = (SITE / "index.html").read_text()
    assert set(re.findall(r'name="interpreter" value="(\w+)"', page)) == set(playground.INTERPRETERS)
    values = lambda id: set(re.findall(r'<option value="(\w+)"', re.search(rf'<select id="{id}">(.*?)</select>', page, re.S)[1]))
    assert values("algebra") == set(playground.ALGEBRAS)
    assert values("format") == set(playground.FORMATS)
    assert values("domain") == {"any", "positive", "negative"}
    # and main.js sends all of the options
    script = (SITE / "main.js").read_text()
    assert set(re.findall(r"(\w+):", re.search(r"options: \{(.*?)\}", script, re.S)[1])) == set(OPTIONS)

# --- answers

def test_answers():
    assert interpret("Polynomial", "value")["answer"] == "11"
    assert interpret("Polynomial", "gradient")["answer"] == "8"  # 3 + 2 + 3
    assert interpret("Polynomial", "ito")["answer"] == "4 dt + 8 dW"  # (6 + 2) / 2
    assert interpret("Polynomial", "degree")["answer"] == "f is a polynomial of degree 3"
    assert interpret("Polynomial", "same")["answer"].startswith("Yes")
    assert interpret(EXAMPLES["Polynomial"]["code"].replace("+ 3)", "+ 4)"), "same")["answer"].startswith("No")
    assert interpret("Polynomial", "semiring", algebra="POLYNOMIALS")["answer"] == "6 + 3·x + x^2 + x^3"
    assert interpret("Polynomial", "semiring")["answer"] == "2"  # min(3 x, 2 x, x + 3, 6)
    assert interpret("Fibonacci", "taylor", order=8)["answer"] == "[1, 1, 2, 3, 5, 8, 13, 21, 34]"
    assert interpret("Energy of a spring", "units")["answer"] == "68.8 kg m^2 s^-2"
    assert interpret("Energy of a spring", "units", of_gradient=True)["answer"] == "39.4 kg m s^-2"
    assert interpret("Chaos", "degree")["answer"] == f"f is a polynomial of degree {2 ** 60}"
    assert interpret("Neural network", "degree")["poor"]
    assert "don’t fit" in interpret("Neural network", "units")["answer"]

def test_nested_in_grad():
    """f' = 3 x^2 + 2 x + 3"""
    assert interpret("Polynomial", "value", of_gradient=True)["answer"] == "8"
    assert interpret("Polynomial", "taylor", of_gradient=True, order=2)["answer"] == "[8, 8, 3]"
    assert interpret("Polynomial", "degree", of_gradient=True)["answer"] == "grad(f) is quadratic"

def test_uncertainty_scales_with_the_slope():
    band = interpret("def f(x): return 3 * x\nx = 1", "uncertainty", noise=0.5)["plots"][0]["band"]
    np.testing.assert_allclose(np.subtract(band["high"], band["low"]) / 2, 1.5)

def test_lowrank_bounds():
    for title in ["Neural network", "Picture"]:
        out = interpret(title, "lowrank")
        error, bound = (line["ys"] for line in out["plots"][-1]["lines"])
        assert len(error) > 10 and all(e <= b for e, b in zip(error, bound))
    for rank in 2, 3:
        plot = interpret("Neural network", "lowrank", rank=rank)["plots"][0]
        (f, approx), band = plot["lines"], plot["band"]
        assert all(l <= y <= h for l, y, h in zip(band["low"], f["ys"], band["high"]))
        assert max(abs(a - b) for a, b in zip(f["ys"], approx["ys"])) > 1e-3
    assert np.max(np.subtract(band["high"], band["low"])) < 1  # it is worth looking at

GRAPH = """
import numpy as np
places = [(0, 0), (1, 0), (1, 1), (2, 0)]
W = np.full((4, 4), np.inf)
for i, j, w in ARROWS: W[i, j] = w
def f(W): return W @ (W @ W + W) + W
"""
ARROWS = [(0, 1, 1.), (0, 2, 2.5), (1, 2, 1.), (1, 3, 4.), (2, 3, 1.)]
PATHS = [("a", "d"), ("a", "c", "e"), ("b", "e")]
LENGTHS = np.array([5., 3., 3.5])

def solve(algebra, arrows=ARROWS, **options):
    out = interpret(GRAPH.replace("ARROWS", repr(arrows)), "semiring", algebra=algebra, **options)
    return out["answer"], [a["use"] for a in out["graph"]["arrows"]]

def test_graph():
    share = lambda weights: [sum(w for w, p in zip(weights, PATHS) if e in p) / sum(weights) for e in "abcde"]
    assert solve("REAL")[0] == "3 paths"
    np.testing.assert_allclose(solve("REAL")[1], share([1, 1, 1]))
    assert solve("MIN_PLUS")[0] == "The shortest path has length 3.00"
    np.testing.assert_allclose(solve("MIN_PLUS")[1], share([0, 1, 0]))
    np.testing.assert_allclose(solve("SOFTMIN", temperature=0.7)[1], share(np.exp(-LENGTHS / 0.7)))
    np.testing.assert_allclose(solve("MAX_TIMES")[1], share([0, 1, 0]))
    assert solve("MAX_TIMES")[0] == "The safest path works 74% of the time"  # exp(-0.3)
    assert solve("BOOLEAN")[0] == "Yes, there is a path"
    assert solve("POLYNOMIALS")[0] == "a·d + b·e + a·c·e"

@pytest.mark.parametrize("algebra", playground.ALGEBRAS)
def test_graph_without_a_path(algebra):
    assert solve(algebra, ARROWS[:3])[0] == "There is no path"

def test_no_gradient_where_there_is_no_function():
    out = interpret("from autodidax.core.primitives import log\nf = lambda x: log(x)\nx = 1", "gradient")
    (f, df), xs = out["plots"][0]["lines"], out["plots"][0]["xs"]
    assert all((y is None) == (dy is None) == (x <= 0) for x, y, dy in zip(xs, f["ys"], df["ys"]))

def test_new_answers():
    waves = interpret("Waves", "chebyshev")
    assert waves["plots"][0]["xs"][0] == -1 and waves["plots"][0]["xs"][-1] == 5
    integral = float(waves["table"]["rows"][0][1])
    xs = np.linspace(-1, 5, 200001)
    ys = np.sin(xs ** 2) * np.exp(-xs / 4)
    assert integral == pytest.approx(np.sum((ys[1:] + ys[:-1]) / 2) * (xs[1] - xs[0]), abs=1e-5)
    # sin(x^2) = 0
    np.testing.assert_allclose([float(v) for v in waves["table"]["rows"][1][1].split(", and")[0].split(", ")],
                               np.sqrt(np.pi * np.arange(8)), atol=1e-4)

    # enough digits to see that it is not one number
    low, high = map(float, re.findall(r"[\d.]+", interpret("Newton’s method", "affine")["answer"]))
    assert low < 2 ** 0.5 < high < low + 1e-5
    assert interpret("Polynomial", "exact", digits=10)["answer"] == "11.0000000000"
    assert interpret("Chaos", "exact")["answer"][:12] != str(float(interpret("Chaos", "value")["answer"]))[:12]

    out = interpret("Cancellation", "precision")
    assert "The worst part is b = 1 " in out["note"] or "cos(x)" in out["note"]
    assert interpret("Cancellation", "precision", format="FLOAT8")["answer"] == "0 instead of 0.499896"
    assert "no difference" in interpret("def f(x): return x + 1\nx = 1", "precision")["note"]

    assert interpret("Loss of a classifier", "convexity")["answer"] == "f is convex"
    assert interpret("Polynomial", "convexity")["poor"]
    assert interpret("Polynomial", "convexity", domain="positive")["answer"] == "f is convex for x ≥ 0"
    assert interpret("Attention", "symmetry")["answer"] == "f is odd, and reorders with the input"

def test_incremental():
    out = interpret("Spreadsheet", "incremental")
    share = re.fullmatch(r"(\S+) of (\S+) operations .*", out["answer"])
    assert int(share[1]) < 20 < 1000 < int(share[2].replace(",", ""))
    rows = [row[1] for row in out["steps"]["rows"]]
    assert rows[0] == "1 of 720" and rows[-1] in ("1 of 10", "0 of 10")
    counts = [int(interpret("Spreadsheet", "incremental", changes=n)["answer"].split(" of ")[0].replace(",", "")) for n in (1, 5, 20)]
    assert counts == sorted(set(counts))
    # with one number that goes in, everything depends on it
    assert interpret("Neural network", "incremental")["poor"]
    assert not interpret("Attention", "incremental")["poor"]
    # but with 64, it is one term in each sum. The first layer: 32 sums, with 1 product and 6 additions
    out = interpret("Neural network, 64 inputs", "incremental")
    first = out["steps"]["rows"][0]
    assert first == ["a = W1 @ x", "32 of 32", f"{32 * 7} of {32 * 127:,}"]
    done, total = re.match(r"(\S+) of (\S+) operations", out["answer"]).groups()
    assert int(done.replace(",", "")) < 0.3 * int(total.replace(",", ""))
    assert ["parts of sums", "none", f"{32 * 127:,} numbers"] in [row[:3] for row in out["carried"]["rows"]]

# --- step by step

def steps(code, interpreter, **options): return interpret(code, interpreter, **options)["steps"]["rows"]
SQUARE = "from autodidax.core.primitives import sin\ndef f(x): return sin(x) * x + 2 * x\nx = 1"

def test_steps_are_named():
    assert [row[0] for row in steps(SQUARE, "value")] == ["a = sin(x)", "b = a * x", "c = 2 * x", "d = b + c"]
    names = [row[0] for row in steps("Neural network", "value")]
    assert names[0] == "a = W1 * x" and "W3 @" in names[-1] and not any("constant" in name for name in names)

def test_steps():
    s = np.sin(1.)
    close = lambda shown, expected: np.testing.assert_allclose([float(v) for v in shown], expected, rtol=1e-5)
    close([row[1] for row in steps(SQUARE, "value")], [s, s, 2, s + 2])
    # d(output) / d(sin x) = x = 1, and the others are only added
    close([row[2] for row in steps("def f(x):\n    y = 3 * x\n    return y * y\nx = 1", "gradient")], [6, 1])
    assert [row[1] for row in steps("Polynomial", "degree")] == ["polynomial of degree 3", "quadratic", "polynomial of degree 3", "linear", "polynomial of degree 3", "polynomial of degree 3"]
    assert [row[1] for row in steps("Polynomial", "taylor", order=2)][:2] == ["[1, 3, 3]", "[1, 2, 1]"]
    assert steps("def f(x): return x * x\nx = 3", "ito") == [["a = x * x", "9", "1", "6"]]
    assert steps("Polynomial", "semiring", algebra="POLYNOMIALS")[-1][1] == "6 + 3·x + x^2 + x^3"
    # stops at the first problem
    assert [row[1] for row in steps("Polynomial", "units")] == ["m^3", "m^2", "stops here: units don't match, m^3 and m^2"]

def test_steps_of_paths():
    """Bellman-Ford: the shortest path with at most 1, 2, 3 arrows"""
    out = interpret(GRAPH.replace("ARROWS", repr(ARROWS)), "semiring")["steps"]
    assert [row[1] for row in out["rows"]] == ["3.5", "3.5", "3", "3"]
    assert "start to end" in out["caption"]

def test_no_steps_without_a_jaxpr():
    out = interpret("def f(x):\n    return x if x > 0 else -x\nx = -2", "value")
    assert out["answer"] == "2" and out["steps"] is None and out["carried"] is None

# --- what a number turns into

@pytest.mark.parametrize("title, interpreter", [(t, i) for t, e in EXAMPLES.items() for i in e["suits"]])
def test_carried_by_every_suitable_example(title, interpreter):
    out = interpret(title, interpreter)["carried"]
    n = len(out["columns"])
    assert n >= 3 and out["columns"][1] and all(len(row) == n and all(row[1:]) for row in out["rows"])

def carried(code, interpreter, **options):
    """{field: (of the input, of the first result)}"""
    out = interpret(code, interpreter, **options)["carried"]
    return {row[0]: tuple(row[1:3]) for row in out["rows"]}, out["tracer"]

def test_carried_tracers():
    """The real objects. For f(x) = 3 x + ... in x = 2"""
    code = "from autodidax.core.primitives import exp\ndef f(x): return x * x + exp(x)\nx = 2"
    see = lambda *args, **kwargs: carried(code, *args, **kwargs)
    assert interpret(code, "taylor")["carried"]["columns"] == ["", "x", "a = x * x", ""]
    before = {"before": ("2", "4")}
    # (2 + t)^2 = 4 + 4 t + t^2
    assert see("taylor", order=2) == ({**before, ".coeffs[0]": ("2", "4"), ".coeffs[1]": ("1", "4"), ".coeffs[2]": ("0", "1")}, "TaylorTracer")
    # (dx)^2 = dt, so a drift of 1
    assert see("ito") == ({**before, ".process.val": ("2", "4"), ".process.drift": ("0", "1"), ".process.diffusion": ("1", "4")}, "ItoTracer")
    assert see("uncertainty") == ({**before, ".mean": ("2", "4"), ".jac": ("[1]", "[4]")}, "VarTracer")
    assert see("gradient") == ({**before, ".primal": ("2", "4"), ".tangent": ("dx", "(dx * 2) + (2 * dx)")}, "JVPTracer")
    assert see("semiring", algebra="MIN_PLUS")[0][".val"] == ("2", "4")   # 2 + 2, and not 2 * 2
    assert see("semiring", algebra="MAX_TIMES")[0]["._trace.semiring"] == ("(max, x)",) * 2
    assert see("degree") == ({**before, ".hi": ("1", "2"), ".lo": ("1", "2")}, None)
    assert see("exact") == ({"before": ("2", "7.38906"), ".val.fraction": ("2", "none"), ".val.rule": ("none", "a function of 1 number")}, "ExactTracer")
    assert see("precision")[1] == "RoundedTracer"
    # x = 2 + 3 T1, so x^2 = 4 + 12 T1 + 9 T1^2, with T1^2 = (1 + T2) / 2
    assert see("chebyshev")[0][".coeffs"] == ("[2, 3]", "[8.5, 12, 4.5]")
    assert see("chebyshev")[0]["domain"] == ("-1 to 5",) * 2
    # (2 + 0.1 e1)^2 = 4 + 0.4 e1 + 0.01 e1^2, and the last part is in 0.005 ± 0.005
    assert see("affine")[0][".form"][0] == "2 + 0.1·e1"
    assert see("affine")[0][".form"][1].startswith("4.005 + 0.4·e1")
    for i in 0, 1:
        low, value, high = (float(see("rounding")[0][k][i]) for k in (".bounds[0]", ".primal", ".bounds[1]"))
        assert low < value < high < low + 1e-14

def test_carried_paths():
    """W @ W: the paths of two arrows. From the start, the first place that they go to is c = 0 -> 1 -> 2"""
    graph = GRAPH.replace("ARROWS", repr(ARROWS))
    out = interpret(graph, "semiring")["carried"]
    assert [row[1:3] for row in out["rows"][:2]] == [["2.5", "inf"], ["2.5", "2"]]
    assert out["caption"] == "Of each matrix, this is the entry from the start to place 2."
    assert [row[1:3] for row in interpret(graph, "semiring", algebra="POLYNOMIALS")["carried"]["rows"]][1] == ["b", "a·c"]

def test_carried_without_numbers():
    fields, tracer = carried("Attention", "program")
    assert tracer == "JaxprTracer" and fields[".aval"] == ("float64[8,6]", "float64[8,4]")
    assert carried("Attention", "cost")[0]["operations"] == ("0", str(8 * 4 * (2 * 6 - 1)))
    fields, tracer = carried("Attention", "symmetry")
    assert tracer is None and fields[".parity"] == ("−1 (odd)",) * 2 and fields[".axes"] == ("(moved, fixed)",) * 2
    assert carried("Energy of a spring", "units")[0][".unit"] == ("m", "m^2")
    assert carried("Spreadsheet", "incremental")[0]["changed"] == ("1 of 720", "1 of 720")
    # prices * amounts is a straight line, and 0 or more if amounts is
    fields, _ = carried("Spreadsheet", "convexity", domain="positive")
    assert fields[".convex"] == fields[".concave"] == fields[".nonneg"] == ("yes", "yes") and fields[".nonpos"] == ("not known",) * 2

def test_carried_low_rank():
    """The input of the network is no matrix, so this shows one of its weights"""
    out = interpret("Neural network", "lowrank", rank=3)["carried"]
    row = {r[0]: r[1:-1] for r in out["rows"]}
    assert out["columns"][3] == "W2" and row["before"][2] == "16 × 16 numbers"
    assert row[".approx.factors.u"] == ["none", "none", "16 × 3 numbers"] and row[".approx.factors.s"][2] == "3 numbers"
    assert row[".approx.error"][0] == "0" and 0 < float(row[".approx.error"][2]) < 0.1
    fields, tracer = carried("Picture", "lowrank", rank=2)
    assert tracer == "LowRankTracer" and fields[".approx.factors.v"] == ("40 × 2 numbers",) * 2

def test_carried_if_the_units_do_not_fit():
    """sin(x) for x in metres: there is an x, but no sin(x)"""
    out = interpret("from autodidax.core.primitives import sin\ndef f(x): return sin(x)\nx = 1", "units")
    assert out["poor"] and out["carried"]["columns"] == ["", "x", ""] and [r[1] for r in out["carried"]["rows"]] == ["1", "1", "m"]

# --- mistakes in the program

@pytest.mark.parametrize("code, message", [
    ("def f(x) return x", "SyntaxError on line 1"),
    ("x = 1\n\ndef f(x):\n    return x + y", "NameError on line 4: name 'y'"),
    ("x = 1", "define a function f"),
    ("def f(x, y): return x\nx = 1", "Define y"),
    ("def f(x): return x, x\nx = 1", "one number or array"),
])
def test_mistakes(code, message):
    assert message in interpret(code, "value")["error"]

def test_print():
    assert interpret("print('hi')\ndef f(x): return x\nx = 1", "value")["printed"] == "hi\n"

def test_build(tmp_path):
    out = build.build(tmp_path / "site")
    page = (out / "index.html").read_text()
    data = re.search(r'<script id="examples" type="application/json">(.*?)</script>', page, re.S)[1]
    assert [e["title"] for e in json.loads(data)] == list(EXAMPLES)
    names = zipfile.ZipFile(out / "autodidax.zip").namelist()
    assert "autodidax/tools/vjp.py" in names and not any("tests" in n for n in names)

# --- dice and secrets

def test_dice():
    code = "from autodidax.core.primitives import greater\nfrom autodidax.tools.dice import die\n"
    two = interpret(code + "def f(x, y): return x + y\nx, y = die(6), die(6)", "dice")
    assert two["answer"] == "On average 7, and most often 7" and two["table"]["rows"][0] == ["2", "1/36", "2.78%"]
    assert two["plots"][0]["xs"] == list(range(2, 13)) and two["plots"][0]["bars"]
    np.testing.assert_allclose(sum(two["plots"][0]["lines"][0]["ys"]), 1.)
    same = interpret(code + "def f(x): return x + x\nx = die(6)", "dice")
    assert same["plots"][0]["xs"] == [2, 4, 6, 8, 10, 12]
    assert interpret(code + "def f(x): return greater(x, 4.)\nx = die(6)", "dice")["answer"] == "True, with probability 33.3%"
    assert "Nothing is random" in interpret("Polynomial", "dice")["error"]
    several = code.replace("die\n", "roll\n") + "def f(x): return x * 2\nx = "
    assert interpret(several + "roll(3)", "dice")["answer"] == "On average [7, 7, 7]"
    many = interpret(several + "roll(12)", "dice")
    assert many["answer"] == "an array of shape 12, with a distribution for each number" and many["pictures"][0]["values"] == [7.] * 12
    # the other interpreters get one roll
    assert interpret("Dice", "value")["answer"] in map(str, range(3, 19))
    rows = interpret("Dice", "dice")["steps"]["rows"]
    assert rows[0][1:] == ["4 to 24", "21", "14"]

def test_dice_carry_a_recipe():
    fields, tracer = carried("Dice", "dice")
    assert tracer == "DiceTracer"
    assert fields[".val.inputs"][0] == "none, it is a die" and fields["the answer"][0].startswith("{1: 1/6, 2: 1/6")

def test_secret():
    out = interpret("Salaries", "secret")
    assert float(out["answer"]) == pytest.approx(120 - 443 / 8, abs=1e-3) and "No computer has seen salaries" in out["note"]
    assert [r[0] for r in out["table"]["rows"]] == ["x − a", "y − b", "x + r", "the answer"]
    assert [p["name"] for p in out["pictures"]] == ["salaries", *(f"what computer {i} has" for i in (1, 2, 3))]
    assert len(interpret("Salaries", "secret", computers=5)["pictures"]) == 6
    assert "sin of a secret" in interpret("Neural network", "secret")["error"]

def test_secret_pieces_add_up():
    out = playground.interpret("def f(x): return x * 2 + 1\nx = 1.5", "secret", OPTIONS)
    pieces = {row[0]: row[1:3] for row in out["carried"]["rows"]}
    total = sum(int(pieces[f".pieces[{i}]"][0]) for i in range(3)) % 2 ** 64
    assert out["carried"]["tracer"] == "SecretTracer" and total == 1.5 * 2 ** 16
    assert [row[2] for row in out["steps"]["rows"]] == ["3", "4"]
