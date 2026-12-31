import numpy as np

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.dice import DiceTrace, DiceTracer, Distribution, Joint, Random, TooManyOutcomes, concrete, objects
from autodidax.utils.tree import flatten_fun, tree_flatten, tree_unflatten

def die(sides=6): return Distribution({i: 1 for i in range(1, sides + 1)})
def coin(p=0.5): return Distribution({0: 1 - p, 1: p})

def roll(n, sides=6):
    """n dice, that don't know about each other"""
    out = np.empty(n, object)
    for i in range(n): out[i] = die(sides)
    return out

def distribution(f):
    """
    The exact distribution of f(*args), if the arguments are random. An argument is a number, a
    `Distribution`, or an array with those. Each one is rolled once, independent of all others,
    even if they are the same python object.

    The result has a `Distribution` for each number that f returns. If f returns an array, then
    those are the distributions of its elements, one by one. (They don't say how they are related.)
    """
    def distribution_f(*args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(f, in_tree)
        with new_main(DiceTrace) as main:
            trace = DiceTrace(main)
            outs = f_flat(*(DiceTracer(trace, *random_input(x)) for x in args_flat))
            outs = [full_raise(trace, out).val for out in outs]
        return tree_unflatten(out_tree(), [distributions(out) for out in outs])
    return distribution_f

def random_input(x):
    x = concrete(x)
    if isinstance(x, Distribution) or np.asarray(x).dtype == object:
        x = objects(x)
        for i in np.ndindex(x.shape):
            if isinstance(x[i], Distribution): x[i] = Random(None, (), x[i])
        return x, np.float64
    return objects(np.asarray(x)), np.asarray(x).dtype

def distributions(out):
    """one by one, because a table for all of them together could be huge"""
    result = np.empty(out.shape, object)
    for i in np.ndindex(out.shape):
        result[i] = Joint([out[i]]).distribution(out[i]) if isinstance(out[i], Random) else Distribution({out[i]: 1})
    return result[()]
