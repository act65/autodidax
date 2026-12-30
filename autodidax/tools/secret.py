import numpy as np

from autodidax.core.tracer import new_main
from autodidax.core.utils import full_raise
from autodidax.interpreters.secret import Computers, SecretTrace, SecretTracer, concrete, decode, encode
from autodidax.utils.tree import flatten_fun, tree_flatten, tree_unflatten

class Secret:
    """
    run = secret(f, computers=3). Then run(*args) returns f(*args), up to small rounding errors, but no
    computer gets to see an input, or anything in between. Only the output is published. After that:
      run.published   what the computers told each other: a list of (reason, numbers modulo 2^64)
      run.pieces      the pieces of each input: (computers, *shape)
      run.sent        how many numbers each computer published

    With a seed, the pieces are the same each time. That is for tests only.
    """
    def __init__(self, f, computers=3, seed=None):
        if computers < 2: raise ValueError("a secret needs to be shared by 2 computers or more")
        self.f, self.computers, self.seed = f, computers, seed

    def __call__(self, *args):
        args_flat, in_tree = tree_flatten(args)
        f_flat, out_tree = flatten_fun(self.f, in_tree)
        S = Computers(self.computers, self.seed)
        with np.errstate(over='ignore'): self.pieces = [S.share(encode(np.asarray(concrete(x), float))) for x in args_flat]
        with new_main(SecretTrace, S) as main:
            trace = SecretTrace(main)
            outs = f_flat(*(SecretTracer(trace, p) for p in self.pieces))
            outs = [reveal(S, full_raise(trace, out)) for out in outs]
        self.published, self.triples = S.published, S.triples
        return tree_unflatten(out_tree(), outs)

    @property
    def sent(self): return sum(np.size(x) for _, x in self.published)

def reveal(S, out):
    if out.pieces is None: return out.public[()]
    with np.errstate(over='ignore'): x = S.publish("the answer", out.pieces)
    return x.astype(bool)[()] if out.bool else decode(x)[()]

secret = Secret
