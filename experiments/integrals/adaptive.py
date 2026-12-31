"""
The networks of accuracy.py, with an adaptive rule for the whole integrand. It uses the same criterion as the
interpreter. The time of the interpreter is measured again here, one right after the other.

    python -m experiments.integrals.adaptive ACTIVATION ...
"""
import sys

import numpy as np

from autodidax.interpreters.chebyshev import Unresolved
from experiments.integrals.accuracy import SCALES, best_of, network, reference
from experiments.integrals.common import by_adaptive, by_series, finished, save

def main(names):
    file = f"adaptive_{names[0]}"
    done = {(r["activation"], r["scale"], r["seed"]) for r in finished(file)}
    flat = lambda d: np.concatenate([d[k] for k in sorted(d)])
    for name in names:
        for scale in SCALES:
            for seed in range(10):
                if (name, scale, seed) in done: continue
                g, p = network(name, scale, seed)
                Z, pull, _ = reference(g, p)
                dZ = flat(pull(1.))
                row = {"activation": name, "scale": scale, "seed": seed, "Z": Z, "seconds": {}}
                for method, integrate in [("adaptive", by_adaptive), ("series", by_series)]:
                    try:
                        with np.errstate(all="ignore"):
                            z, pull, n = integrate(g, p)
                            row[method] = {"degree": n, "value": abs(z / Z - 1), "gradient": np.linalg.norm(flat(pull(1.)) - dZ) / np.linalg.norm(dZ)}
                            row["seconds"][method] = best_of(lambda: integrate(g, p)[1](1.))
                    except (Unresolved, ZeroDivisionError, FloatingPointError) as e: row[method] = {"unresolved": str(e)}
                save(file, row)

if __name__ == "__main__": main(sys.argv[1:])
