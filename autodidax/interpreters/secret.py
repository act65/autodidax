"""
Compute with numbers that nobody knows.

A secret number x is cut into random pieces that add up to it, and each computer gets one of them:

    x = x_1 + x_2 + x_3        (integers modulo 2^64)

All but one of the pieces together are just random numbers, so they say nothing about x. But the
computers can calculate with them:

+         each computer adds its own pieces. No messages.
x         needs help. Before the program starts, a dealer hands out pieces of random a, b and a b, and
          then goes home. The computers publish x - a and y - b, which are just as random as a and b.
          And x y = a b + (x - a) b + a (y - b) + (x - a)(y - b), where each part is a known number
          times a secret. (This is called a Beaver triple.)
x > 0     look at the bits of x: publish x + r, for a random r of which the bits were handed out, and
          then do a subtraction in binary, with secret bits.

A fraction is an integer: x stands for x / 2^16. The product of two has 32 bits behind the point, so 16
of them need to be dropped. That can be wrong by 2^-16.

This keeps the inputs secret, if at least one computer keeps its pieces to itself, and if all of them follow
the rules. A result should stay below 2^30: nobody can see that it did not. The program, its constants and all shapes are public. And here the "computers" are the rows of an
array in a single process, so it is a simulation of the protocol, not a way to protect something.
"""
import os

import numpy as np

from autodidax.core.array import ConcreteArray, ShapedArray
from autodidax.core.primitives import (
    add_p, mul_p, neg_p, div_p, pow_p, matmul_p, min_p, reduce_min_p, reduce_sum_p, transpose_p,
    broadcast_p, greater_p, less_p, where_p)
from autodidax.core.tracer import Trace, Tracer
from autodidax.interpreters.eval import impl_rules

FRACTION = 16                      # bits behind the point
ONE = 2 ** FRACTION
# With twice the number of bits behind the point, a number needs to stay below 2^62
LARGEST = 2. ** (62 - 2 * FRACTION)
u64 = np.uint64

def encode(x, bits=FRACTION):
    """as an integer modulo 2^64"""
    x = np.asarray(x)
    if x.dtype == bool: return x.astype(u64)
    if not np.all(np.abs(x) < LARGEST): raise ValueError(f"these numbers need to be between -{LARGEST:g} and {LARGEST:g}")
    return np.rint(x.astype(float) * 2. ** bits).astype(np.int64).astype(u64)

def decode(x, fraction=FRACTION): return x.astype(np.int64) / 2. ** fraction

class Computers:
    """
    What happens between the computers. `published` has everything that they tell each other: a list of
    (reason, the numbers that everyone now knows).
    """
    def __init__(self, n, seed=None):
        self.n, self.published = n, []
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.triples = 0  # how many numbers the dealer made products of

    def random(self, shape):
        """uniform: each integer modulo 2^64 is equally likely"""
        if self.rng is not None: return self.rng.integers(0, 2 ** 64, shape, u64)
        return np.frombuffer(os.urandom(8 * int(np.prod(shape, dtype=int))), u64).reshape(shape)

    def share(self, x):
        """cut into pieces: (n, *shape)"""
        pieces = self.random((self.n - 1, *np.shape(x)))
        return np.concatenate([pieces, (x - np.sum(pieces, 0, u64))[None]])

    def publish(self, reason, pieces):
        """every computer tells its piece, so now all of them know the number"""
        x = np.sum(pieces, 0, u64)
        self.published.append((reason, x))
        return x

    def add_public(self, pieces, c):
        """only one computer has to do something"""
        out = np.array(np.broadcast_to(pieces, (self.n, *np.broadcast_shapes(pieces.shape[1:], np.shape(c)))))
        out[0] += c
        return out

    def multiply(self, x, y, product=np.multiply):
        """for any product with p(x + a, y) = p(x, y) + p(a, y), and the same for y"""
        a, b = self.random(x.shape[1:]), self.random(y.shape[1:])
        c = product(a, b)
        self.triples += np.size(c)
        a_, b_, c_ = self.share(a), self.share(b), self.share(np.asarray(c))
        d, e = self.publish("x - a", x - a_), self.publish("y - b", y - b_)
        out = np.stack([c_[i] + product(d, b_[i]) + product(a_[i], e) for i in range(self.n)])
        return self.add_public(out, product(d, e))

    def drop_fraction(self, x, bits=FRACTION):
        """divide by 2^bits, and forget the rest"""
        # From here on, all is positive: between 0 and 2^63
        x = self.add_public(x, u64(2 ** 62))
        r = self.random(x.shape[1:])
        top, high = self.share(r >> u64(63)), self.share(r >> u64(bits))
        c = self.publish("x + r", x + self.share(r))
        # If r >= 2^63 and c < 2^63, then x + r became too large, and lost 2^64
        lost = top * (u64(1) - (c >> u64(63)))
        out = lost * u64(2 ** (64 - bits)) - high
        return self.add_public(out, (c >> u64(bits)) - u64(2 ** (62 - bits)))

    def negative(self, x):
        """pieces of 1 where x < 0, and of 0 elsewhere"""
        r = self.random(x.shape[1:])
        places = np.arange(64, dtype=u64).reshape(64, *[1] * r.ndim)
        r_bits = self.share((r >> places) & u64(1))                    # (n, 64, *shape)
        c = self.publish("x + r", x + self.share(r))
        c_bits = (c >> places) & u64(1)
        # x = c - r. In the subtraction of the last 63 bits, do we have to borrow? That is if c < r: in the first
        # place (from the top) where they differ, r has a 1
        low_r, low_c = r_bits[:, :63][:, ::-1], c_bits[:63][::-1]
        differ = self.add_public(low_r * (u64(1) - u64(2) * low_c), low_c)
        same_until = self.running_product(self.add_public(-differ, u64(1)))  # of 1 - differ
        one = np.zeros_like(same_until[:, :1])
        one[0] = 1
        before = np.concatenate([one, same_until[:, :-1]], 1)
        first = before - same_until                                    # 1 in that place only
        # c < r if c has a 0 in that place
        borrow = np.sum(first * (u64(1) - low_c), 1, u64)
        top_r, top_c = r_bits[:, 63], c_bits[63]
        both = self.multiply(top_r, borrow)
        either = top_r + borrow - u64(2) * both                        # exclusive or
        return self.add_public(either * (u64(1) - u64(2) * top_c), top_c)

    def running_product(self, x):
        """x_1, x_1 x_2, x_1 x_2 x_3, ... along axis 1, with log2(63) rounds of messages"""
        step, n = 1, x.shape[1]
        while step < n:
            x = np.concatenate([x[:, :step], self.multiply(x[:, step:], x[:, :-step])], 1)
            step *= 2
        return x

class SecretTracer(Tracer):
    """pieces: (computers, *shape). Or `public`, for a number that everyone may know, like a constant"""
    def __init__(self, trace, pieces=None, public=None, bool=False):
        self._trace = trace
        self.pieces, self.public, self.bool = pieces, public, bool

    @property
    def aval(self):
        if self.pieces is None: return ConcreteArray(self.public)
        return ShapedArray(self.pieces.shape[1:], np.bool_ if self.bool else np.float64)

def concrete(x):
    if isinstance(x, Tracer):
        raise TypeError("secret needs concrete values. Try secret(grad(f)) instead of grad(secret(f))")
    return x

class SecretTrace(Trace):
    """global_data: the `Computers`"""
    def pure(self, val):
        return SecretTracer(self, public=np.asarray(concrete(val)))
    lift = pure

    def process_primitive(self, primitive, tracers, params):
        if all(t.pieces is None for t in tracers):
            return [SecretTracer(self, public=np.asarray(impl_rules[primitive](*(t.public for t in tracers), **params)[0]))]
        if primitive not in secret_rules:
            raise TypeError(f"{primitive.name} of a secret number. Only +, -, x, comparisons, and division by something public work here")
        with np.errstate(over='ignore'):  # going around is the point of integers modulo 2^64
            pieces = secret_rules[primitive](self.main.global_data, *tracers, **params)
        keeps_type = primitive in (transpose_p, broadcast_p) and tracers[0].bool
        return [SecretTracer(self, pieces, bool=primitive in (greater_p, less_p) or keeps_type)]

secret_rules = {}

def numbers(S, x):
    """pieces of the fixed point numbers. A boolean is 0 or 1"""
    if x.pieces is None: return S.add_public(np.zeros((S.n, *x.public.shape), u64), encode(x.public.astype(float)))
    return x.pieces * u64(ONE) if x.bool else x.pieces

def align(x, ndim):
    """as numpy does for shapes, but the computers stay in front"""
    return x.reshape(len(x), *[1] * (ndim - x.ndim + 1), *x.shape[1:])

def aligned(S, *xs):
    pieces = [numbers(S, x) for x in xs]
    ndim = max(p.ndim - 1 for p in pieces)
    return [align(p, ndim) for p in pieces]

def add_rule(S, x, y):
    if x.pieces is None: x, y = y, x
    if y.pieces is None: return S.add_public(align(numbers(S, x), max(x.pieces.ndim - 1, y.public.ndim)), encode(y.public.astype(float)))
    x, y = aligned(S, x, y)
    return x + y
secret_rules[add_p] = add_rule
secret_rules[neg_p] = lambda S, x: -numbers(S, x)

def product_rule(product):
    def rule(S, x, y):
        if x.pieces is not None and y.pieces is not None:
            return S.drop_fraction(S.multiply(numbers(S, x), numbers(S, y), product))
        # A public number can have more bits behind the point, if it is small. Otherwise 1 / 1000 has only 2 digits
        c = (y if x.pieces is not None else x).public.astype(float)
        size = np.max(np.abs(c), initial=0.)
        bits = FRACTION + (min(24, max(0, -int(np.ceil(np.log2(size))))) if 0 < size < np.inf else 0)
        c = encode(c, bits)
        if x.pieces is None: out = np.stack([product(c, piece) for piece in numbers(S, y)])
        else: out = np.stack([product(piece, c) for piece in numbers(S, x)])
        return S.drop_fraction(out, bits)
    return rule
secret_rules[mul_p], secret_rules[matmul_p] = product_rule(np.multiply), product_rule(np.matmul)

def div_rule(S, x, y):
    if y.pieces is not None: raise TypeError("division by a secret number is not possible here")
    with np.errstate(divide='ignore'): inverse = 1. / y.public
    return secret_rules[mul_p](S, x, SecretTracer(x._trace, public=np.asarray(inverse)))
secret_rules[div_p] = div_rule

def pow_rule(S, x, n):
    if n.pieces is not None or np.size(n.public) == 0 or np.any(n.public != n.public.ravel()[0]) or n.public.ravel()[0] % 1 or n.public.ravel()[0] < 0:
        raise TypeError("a secret number to the power n is only possible for n = 0, 1, 2, ...")
    k = int(n.public.ravel()[0])
    shape = np.broadcast_shapes(x.pieces.shape[1:], n.public.shape)
    if k == 0: return numbers(S, SecretTracer(x._trace, public=np.ones(shape)))
    out, power = np.broadcast_to(align(numbers(S, x), len(shape)), (S.n, *shape)), None
    while k:  # repeated squaring
        if k % 2: power = out if power is None else S.drop_fraction(S.multiply(power, out))
        k //= 2
        if k: out = S.drop_fraction(S.multiply(out, out))
    return power
secret_rules[pow_p] = pow_rule

def below(S, x, y):
    x, y = aligned(S, x, y)
    return S.negative(x - y)
secret_rules[less_p] = below
secret_rules[greater_p] = lambda S, x, y: below(S, y, x)

def choose(S, bit, x, y):
    """x where the bit is 1, and y elsewhere. A bit has no fraction, so there is nothing to round"""
    ndim = max(bit.ndim, x.ndim, y.ndim) - 1
    bit, x, y = (align(p, ndim) for p in (bit, x, y))
    return y + S.multiply(bit, x - y)

def where_rule(S, cond, x, y):
    if cond.pieces is not None and not cond.bool: raise TypeError("where needs a boolean")
    x, y = aligned(S, x, y)
    if cond.pieces is None:
        c = cond.public.astype(u64)
        ndim = max(x.ndim - 1, c.ndim)
        x, y = align(x, ndim), align(y, ndim)
        return y + (x - y) * c
    return choose(S, cond.pieces, x, y)
secret_rules[where_p] = where_rule

def min_rule(S, x, y):
    x, y = aligned(S, x, y)
    return choose(S, S.negative(x - y), x, y)
secret_rules[min_p] = min_rule

def reduce_min_rule(S, x, *, axis):
    """a tournament"""
    x = numbers(S, x)
    x = np.moveaxis(x, [ax + 1 for ax in axis], range(1, len(axis) + 1))
    x = x.reshape(S.n, -1, *x.shape[len(axis) + 1:])
    if x.shape[1] == 0: raise ValueError("the minimum of nothing")
    while x.shape[1] > 1:
        half = x.shape[1] // 2
        a, b, rest = x[:, :half], x[:, half:2 * half], x[:, 2 * half:]
        x = np.concatenate([choose(S, S.negative(a - b), a, b), rest], 1)
    return x[:, 0]
secret_rules[reduce_min_p] = reduce_min_rule

secret_rules[reduce_sum_p] = lambda S, x, *, axis: np.sum(numbers(S, x), tuple(ax + 1 for ax in axis), u64) if axis else numbers(S, x)
secret_rules[transpose_p] = lambda S, x, *, perm: np.transpose(x.pieces, (0, *(ax + 1 for ax in perm)))
secret_rules[broadcast_p] = lambda S, x, *, shape, axes: np.stack([impl_rules[broadcast_p](p, shape=shape, axes=axes)[0] for p in x.pieces])
