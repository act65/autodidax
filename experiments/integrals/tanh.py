"""
Why does the interpreter refuse tanh networks? tanh(w x) on [-4, 4], written as 1 - 2 / (1 + exp(2 w x)).
Each step is a series with an error relative to its largest value, here exp(8 w). But 1 + exp(2 w x) is about 1 on the left.

    python -m experiments.integrals.tanh
"""
import numpy as np

from autodidax.core.primitives import exp
from autodidax.interpreters.chebyshev import Unresolved
from autodidax.tools.chebyshev import chebyshev
from experiments.integrals.common import clenshaw_curtis, finished, save

def main():
    done = {r["w"] for r in finished("tanh")}
    for w in (0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 6.):
        if w in done: continue
        row = {"w": w, "largest": np.exp(8 * w)}
        bottom = chebyshev(lambda x: 1. + exp(2. * w * x), (-4., 4.))
        xs = np.linspace(-4, 0, 201)
        row["error_of_denominator"] = np.max(np.abs(np.array([float(bottom(x)) for x in xs]) - 1 - np.exp(2 * w * xs)))
        try: row["interpreter"] = chebyshev(lambda x: 1. - 2. / (1. + exp(2. * w * x)), (-4., 4.)).degree
        except (Unresolved, ZeroDivisionError) as e: row["interpreter"] = str(e)
        row["adaptive"] = clenshaw_curtis(lambda x: np.tanh(w * x)[:, None])[1]
        save("tanh", row)
        print(row, flush=True)

if __name__ == "__main__": main()
