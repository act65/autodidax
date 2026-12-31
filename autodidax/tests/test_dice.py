"""The truth, in most of these tests: try every combination of the inputs."""
import itertools as it
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from autodidax.core.primitives import cos, exp, greater, less, minimum, reduce_min, reduce_sum, where
from autodidax.interpreters.dice import LIMIT, Distribution, Joint, Random, TooManyOutcomes
from autodidax.tests.cases import CASES
from autodidax.tools.dice import coin, die, distribution, roll
from autodidax.tools.vjp import grad

def brute_force(f, dice):
    """for an f of one array"""
    out = Counter()
    for values in it.product(*(d.probabilities.items() for d in dice)):
        p = Fraction(1)
        for _, q in values: p *= q
        out[float(f(np.array([v for v, _ in values], float)))] += p
    return {v: p for v, p in out.items() if p}

LOADED = Distribution({-1: 1, 0.5: 2, 2: 4})

PROGRAMS = {
    "sum": lambda x: reduce_sum(x),
    "best": lambda x: -reduce_min(-x),
    "drop_lowest": lambda x: reduce_sum(x) - reduce_min(x),
    "shared": lambda x: x[0] * x[1] + x[0] * x[2] if isinstance(x, np.ndarray) else x @ np.array([1., 0, 0, 0]) * (x @ np.array([0, 1., 1., 0])),
    "cancels": lambda x: reduce_sum(x) - x @ np.ones(4) + x @ np.array([0, 0, 1., 0]),
    "event": lambda x: greater(reduce_sum(x), reduce_min(x) * 5.),
    "count": lambda x: reduce_sum(greater(x, 1.)),
    "branch": lambda x: where(less(x, 1.), exp(x), x ** -1) @ np.array([1., 2., 0., -1.]),
    "matrix": lambda x: x @ (np.arange(16.).reshape(4, 4) % 5) @ x,
}

@pytest.mark.parametrize("name", PROGRAMS)
def test_every_combination(name):
    f, dice = PROGRAMS[name], [die(6), LOADED, die(3), LOADED]
    x = np.empty(4, object)
    x[:] = dice
    out, truth = distribution(f)(x).probabilities, brute_force(f, dice)
    assert sum(out.values()) == 1
    # the order of additions can differ, so values can be off by a rounding error
    merge = lambda d: {k: sum(p for v, p in d.items() if round(float(v), 9) == k) for k in {round(float(v), 9) for v in d}}
    assert merge(out) == merge(truth)

def test_random_programs():
    """with values that are used again later"""
    rng = np.random.default_rng(0)
    for _ in range(40):
        plan = [(rng.integers(4), *rng.integers(0, 4 + i, 2)) for i in range(6)]
        def f(a, b, c, d):
            values = [a, b, c, d]
            for op, i, j in plan:
                x, y = values[i], values[j]
                values.append([lambda: x + y, lambda: x * y, lambda: minimum(x, y), lambda: where(greater(x, y), x - y, y)][op]())
            return values[-1] - values[-2]
        dice = [die(2), LOADED, die(4), coin(Fraction(1, 3))]
        assert distribution(f)(*dice).probabilities == brute_force(lambda x: f(*x), dice)

def test_same_die_or_another_one():
    assert distribution(lambda x: x + x)(die(2)).probabilities == {2: Fraction(1, 2), 4: Fraction(1, 2)}
    d = die(2)  # also if it is the same python object
    assert distribution(lambda x, y: x + y)(d, d).probabilities == {2: Fraction(1, 4), 3: Fraction(1, 2), 4: Fraction(1, 4)}
    assert distribution(lambda x: x - x)(die(6)).probabilities == {0: 1}

def test_a_hundred_dice():
    d = distribution(reduce_sum)(roll(100))
    assert sum(d.probabilities.values()) == 1 and d(100) == Fraction(1, 6 ** 100)
    np.testing.assert_allclose([d.mean(), d.variance()], [350, 100 * 35 / 12], rtol=1e-12)
    # the best 9 of 10, for which 6^10 combinations would be too many
    best = distribution(lambda x: reduce_sum(x) - reduce_min(x))(roll(10))
    assert best(54) == Fraction(10 * 5 + 1, 6 ** 10) and 6 ** 10 > LIMIT

def test_forgets_what_is_not_needed():
    x = [Random(None, (), die(6)) for _ in range(30)]
    total = x[0]
    for y in x[1:]: total = Random(lambda a, b: a + b, (total, y))
    joint = Joint([total])
    assert joint.largest <= 6 * (6 * 29)
    assert joint.distribution(total)(30) == Fraction(1, 6 ** 30)

def test_too_many():
    odd = np.sqrt(np.arange(2., 14.))
    with pytest.raises(TooManyOutcomes, match="combinations"): distribution(lambda x: cos(x @ odd))(roll(12))

def test_weights():
    assert coin()(1) == 0.5 and coin(Fraction(1, 3))(0) == Fraction(2, 3)
    assert Distribution({1: 2, 2: 6}) == Distribution({1.0: 1, 2: 3}) != Distribution({1: 1, 2: 1})
    assert repr(die(2)) == "{1: 1/2, 2: 1/2}"
    for bad in {}, {1: 0}, {1: -1, 2: 3}:
        with pytest.raises(ValueError): Distribution(bad)
    np.testing.assert_allclose(distribution(lambda x, y: x * y)(coin(0.3), coin(0.6))(1), 0.18)
    assert distribution(lambda x: x ** 25)(Distribution({10: 1}))(1e25) == 1  # more than fits in an int64

def test_arrays_and_trees():
    out = distribution(lambda t: {"a": t["x"] * t["n"], "b": t["n"]})({"x": roll(2, 2), "n": np.array([1., 3.])})
    assert out["a"].shape == (2,) and out["a"][1].probabilities == {3: Fraction(1, 2), 6: Fraction(1, 2)}
    assert out["b"][1].probabilities == {3: 1}

@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_certain_numbers(case):
    """A distribution with one value is a number"""
    args = case.args()
    out = distribution(case.f)(*(np.vectorize(lambda v: Distribution({v: 1}), otypes=[object])(x) for x in args))
    value = np.vectorize(lambda d: next(iter(d.probabilities)), otypes=[float])(out)
    np.testing.assert_allclose(value, case.np_f(*args), rtol=1e-12)
    plain = distribution(case.f)(*args)
    np.testing.assert_allclose(np.vectorize(lambda d: next(iter(d.probabilities)), otypes=[float])(plain), case.np_f(*args), rtol=1e-12)

def test_with_grad():
    f = lambda x: x ** 3
    assert distribution(grad(f))(die(3)).probabilities == {3: Fraction(1, 3), 12: Fraction(1, 3), 27: Fraction(1, 3)}
    with pytest.raises(TypeError, match="distribution\\(grad"): grad(lambda x: distribution(f)(x))(2.)

def test_can_not_branch_on_a_die():
    with pytest.raises(Exception): distribution(lambda x: x if greater(x, 3.) else -x)(die(6))
    assert distribution(lambda x, n: x if greater(n, 3.) else -x)(die(2), 1.).probabilities == {-2: Fraction(1, 2), -1: Fraction(1, 2)}
