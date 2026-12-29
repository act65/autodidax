import numpy as np
from collections import defaultdict
from itertools import combinations

# --- The Tracer Payload ---
# A class to represent a k-form. It stores coefficients for each basis element.
# e.g., {'x': 2, 'yz': 4} represents 2*dx + 4*dy∧dz
class KForm:
    def __init__(self, coeffs=None):
        # Use a dictionary to store {basis_str: coefficient}
        self.coeffs = defaultdict(float)
        if coeffs:
            self.coeffs.update(coeffs)

    def __str__(self):
        # Sort terms for a canonical representation (e.g., scalar, then 1-forms, etc.)
        sorted_items = sorted(self.coeffs.items(), key=lambda item: (len(item[0]), item[0]))
        parts = []
        for basis, coeff in sorted_items:
            if abs(coeff) < 1e-9: continue # Skip zero terms
            if not basis: # Scalar term
                parts.append(f"{coeff:.2f}")
            else:
                basis_str = '∧'.join('d' + b for b in basis)
                parts.append(f"{coeff:.2f} {basis_str}")
        return " + ".join(parts).replace("+ -", "- ") or "0"

# --- Implementation Rules for Exterior Algebra ---
exterior_impl_rules = {}

# Addition is straightforward: just add the coefficients of corresponding basis elements.
def add_impl(a: KForm, b: KForm):
    new_coeffs = a.coeffs.copy()
    for basis, coeff in b.coeffs.items():
        new_coeffs[basis] += coeff
    return [KForm(new_coeffs)]

exterior_impl_rules['add_p'] = add_impl

# Helper function to canonicalize a basis string, e.g., "yx" -> (-1, "xy")
def canonicalize_basis(basis_str):
    # Rule 1: If any basis vector is repeated (e.g., "xx"), the result is 0.
    if len(set(basis_str)) != len(basis_str):
        return 0.0, ""

    # Rule 2: Sort the basis string to get a canonical order (e.g., "xy" not "yx").
    # Count the number of swaps to determine the sign.
    sign = 1.0
    perm = list(basis_str)
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                sign *= -1.0
                perm[i], perm[j] = perm[j], perm[i]
    
    return sign, "".join(perm)

# Multiplication is the Wedge Product.
def wedge_impl(a: KForm, b: KForm):
    new_coeffs = defaultdict(float)
    # Wedge product is distributive, so we multiply every term by every other term.
    for basis_a, coeff_a in a.coeffs.items():
        for basis_b, coeff_b in b.coeffs.items():
            # Combine the basis strings
            combined_basis = basis_a + basis_b
            
            # Canonicalize the result
            sign, canonical_basis = canonicalize_basis(combined_basis)
            
            # A repeated basis vector: no term (its basis "" would be the scalar part)
            if sign == 0:
                continue

            # Add the result to the new coefficients
            new_coeffs[canonical_basis] += sign * coeff_a * coeff_b
            
    return [KForm(new_coeffs)]

exterior_impl_rules['mul_p'] = wedge_impl

# --- A Simple Trace and Evaluation Context ---
# (This part is simplified as we are not using the full autodidax library)

def wedge(a, b):
    return wedge_impl(a, b)[0]

def add(a, b):
    return add_impl(a, b)[0]

# --- Example Usage ---

# Create our basis 1-forms
dx = KForm({'x': 1.0})
dy = KForm({'y': 1.0})
dz = KForm({'z': 1.0})

if __name__ == "__main__":
    print("--- Basic Properties ---")
    print(f"dx = {dx}")
    print(f"dy = {dy}")

    # Demonstrate anti-commutativity: dx ∧ dy = -dy ∧ dx
    dx_wedge_dy = wedge(dx, dy)
    dy_wedge_dx = wedge(dy, dx)
    print(f"\ndx ∧ dy = {dx_wedge_dy}")
    print(f"dy ∧ dx = {dy_wedge_dx}")

    # Demonstrate the nilpotent property: dx ∧ dx = 0
    dx_wedge_dx = wedge(dx, dx)
    print(f"\ndx ∧ dx = {dx_wedge_dx}")

    # A more complex example
    form1 = add(KForm({'x': 2}), KForm({'y': 3})) # 2dx + 3dy
    form2 = add(KForm({'x': 4}), KForm({'y': -5})) # 4dx - 5dy
    result = wedge(form1, form2)

    print("\n--- Complex Example ---")
    print(f"({form1}) ∧ ({form2})")
    print(f"= {result}")
    print("(Manual check: 2*(-5)dx∧dy + 3*4dy∧dx = -10dx∧dy - 12dx∧dy = -22dx∧dy)")
