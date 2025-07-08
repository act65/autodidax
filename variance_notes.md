To calculate the covariance between H₁ and H₂, you can use a generalized form of error propagation for covariance. The formula for covariance between two functions of random variables is:
$$
Cov(H_1, H_2) = \sum_i \sum_j \frac{\partial H_1}{\partial x_i} \frac{\partial H_2}{\partial x_j} Cov(x_i, x_j)
$$
In your specific case, where H₁ = g(x,y) and H₂ = h(y,z), the formula becomes:
$$
Cov(H_1, H_2) = \frac{\partial g}{\partial x}\frac{\partial h}{\partial y}Cov(x,y) + \frac{\partial g}{\partial x}\frac{\partial h}{\partial z}Cov(x,z) + \frac{\partial g}{\partial y}\frac{\partial h}{\partial y}Cov(y,y) + \frac{\partial g}{\partial y}\frac{\partial h}{\partial z}Cov(y,z)
$$
This formula accounts for all possible paths through which H₁ and H₂ might be correlated, considering both direct relationships and indirect relationships through shared variables (in this case, y).





https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf
https://en.wikipedia.org/wiki/Propagation_of_uncertainty

To calculate the covariance between H₁ and H₂, you can use a generalized form of the covariance propagation formula. For two functions of multiple random variables, the covariance is given by:
$$
Cov(H_1, H_2) = \sum_i \sum_j \frac{\partial g}{\partial w_i} \frac{\partial h}{\partial w_j} Cov(w_i, w_j)
$$
where w_i and w_j run over all input variables of both functions.
In your specific case, where H₁ = g(x,y) and H₂ = h(y,z), this becomes:
$$
Cov(H_1, H_2) = \frac{\partial g}{\partial x} \frac{\partial h}{\partial y} Cov(x,y) + \frac{\partial g}{\partial x} \frac{\partial h}{\partial z} Cov(x,z) + \frac{\partial g}{\partial y} \frac{\partial h}{\partial y} Cov(y,y) + \frac{\partial g}{\partial y} \frac{\partial h}{\partial z} Cov(y,z)
$$
Note that:

All partial derivatives should be evaluated at the mean values of the variables
The covariance terms (Cov(x,y), Cov(x,z), etc.) can be found in your given covariance matrix Σ_{x,y,z}
If H₁ and H₂ are vector-valued functions (since you mentioned H₁, H₂ ∈ Rᵐ), then the partial derivatives will be Jacobian matrices and the result will be a matrix covariance.


***

Let's derive the generalized covariance propagation formula step by step.

First, recall that covariance between two random variables A and B is defined as:
$$Cov(A,B) = E[(A - E[A])(B - E[B])]$$
For our functions H₁ = g(x,y) and H₂ = h(y,z), we can use Taylor series expansion around the mean values (μx, μy, μz):
H₁ ≈ g(μx,μy) + ∂g/∂x(x-μx) + ∂g/∂y(y-μy)
H₂ ≈ h(μy,μz) + ∂h/∂y(y-μy) + ∂h/∂z(z-μz)
Therefore:
H₁ - E[H₁] ≈ ∂g/∂x(x-μx) + ∂g/∂y(y-μy)
H₂ - E[H₂] ≈ ∂h/∂y(y-μy) + ∂h/∂z(z-μz)
Substituting into the covariance formula:
$$Cov(H₁,H₂) = E[(H₁ - E[H₁])(H₂ - E[H₂])]$$
$$= E[(\frac{\partial g}{\partial x}(x-μx) + \frac{\partial g}{\partial y}(y-μy))(\frac{\partial h}{\partial y}(y-μy) + \frac{\partial h}{\partial z}(z-μz))]$$
Expanding this:
$$= \frac{\partial g}{\partial x}\frac{\partial h}{\partial y}E[(x-μx)(y-μy)] + \frac{\partial g}{\partial x}\frac{\partial h}{\partial z}E[(x-μx)(z-μz)] +$$
$$\frac{\partial g}{\partial y}\frac{\partial h}{\partial y}E[(y-μy)(y-μy)] + \frac{\partial g}{\partial y}\frac{\partial h}{\partial z}E[(y-μy)(z-μz)]$$
Recognize that these expectations are the definitions of covariances:
E[(x-μx)(y-μy)] = Cov(x,y)
E[(x-μx)(z-μz)] = Cov(x,z)
E[(y-μy)(y-μy)] = Var(y) = Cov(y,y)
E[(y-μy)(z-μz)] = Cov(y,z)
Therefore:
$$Cov(H₁,H₂) = \frac{\partial g}{\partial x}\frac{\partial h}{\partial y}Cov(x,y) + \frac{\partial g}{\partial x}\frac{\partial h}{\partial z}Cov(x,z) +$$
$$\frac{\partial g}{\partial y}\frac{\partial h}{\partial y}Cov(y,y) + \frac{\partial g}{\partial y}\frac{\partial h}{\partial z}Cov(y,z)$$

This derivation relies on:

First-order Taylor expansion (linear approximation)
Linearity of expectation
Definition of covariance

The general form comes from extending this pattern to any number of variables.