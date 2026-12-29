# Units that survive a derivative
# Force is minus the gradient of energy. Joules per metre are newtons, so that is what comes out.
from autodidax.tools.units import units, m, s, kg, N
from autodidax.tools.vjp import grad

def energy(height, spring, mass, g):
    return 0.5 * spring * height ** 2 + mass * g * height

args = 2. * m, 5. * (N / m), 3. * kg, 9.8 * (m / s**2)
print("energy", units(energy)(*args))
print("force ", units(lambda *args: -grad(energy)(*args))(*args))

try:
    units(lambda x, t: x + t)(1. * m, 1. * s)
except TypeError as e:
    print("oops  ", e)
