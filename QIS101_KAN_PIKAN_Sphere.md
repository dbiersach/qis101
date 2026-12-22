# QIS101 — KAN, PIKAN and Cartesian sphere visualization

Technical handoff for Codex, based on the December 10, 2026 conversation. This is a consolidated technical record, not a verbatim transcript of the interactive widgets. Code examples have not been executed.

## 1. Kolmogorov–Arnold networks

Traditional MLP layers learn scalar weights and apply fixed nonlinear activations at nodes:

$$y_j=\sigma(\sum_i w_{ji}x_i+b_j).$$

KAN layers learn univariate functions on edges and sum at nodes:

$$y_j=\sum_i\phi_{ji}(x_i).$$

The Kolmogorov–Arnold representation theorem states that a continuous function on the unit hypercube can be represented as

$$f(x_1,\ldots,x_n)=\sum_{q=1}^{2n+1}\Phi_q(\sum_{p=1}^n\phi_{q,p}(x_p)).$$

The theorem does not guarantee smooth or easily learnable constituent functions. Modern KANs generalize the architecture to arbitrary widths and depths. Original KAN edges use a base activation (typically SiLU) and a spline expansion:

$$\phi(t)=w_b b(t)+w_s\sum_k c_k B_k(t).$$

Trainable coefficients determine the function shape. Grid refinement can improve approximation. Alternatives include Gaussian RBFs (FastKAN), Chebyshev polynomials, Fourier bases and wavelets. KANs can be useful for symbolic regression and scientific function fitting, but are not universally superior to MLPs; training cost and parameter budgets matter. The earlier discussion quoted an MNIST benchmark of 97.9% versus 98.2% and 8.3 versus 435.9 seconds; those figures have not been independently verified here and should not be used in teaching materials without checking the original paper.

Example: $f(x,y)=\exp(\sin(\pi x)+y^2)$ has a natural [2,1,1] representation with sine, square and exponential edges.

```python
import torch
from kan import KAN, create_dataset

torch.manual_seed(42)
def f(x):
    return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)

dataset = create_dataset(f, n_var=2)
model = KAN(width=[2, 1, 1], grid=5, k=3, seed=42)
model.fit(dataset, opt="LBFGS", steps=50)
model.plot()
```

## 2. Physics-informed KAN (PIKAN)

A PIKAN minimizes a governing differential equation residual rather than requiring labeled solution samples. For the harmonic oscillator,

$$x''+x=0,\quad x(0)=1,\quad x'(0)=0.$$

The exact solution is $\cos(t)$, used only for validation. The loss is

$$L=\frac1N\sum_i[\hat x''(t_i)+\hat x(t_i)]^2+\lambda[(\hat x(0)-1)^2+\hat x'(0)^2].$$

```bash
pip install torch pykan numpy matplotlib
```

```python
import numpy as np
import torch
import matplotlib.pyplot as plt
from kan import KAN

torch.manual_seed(42)
torch.set_default_dtype(torch.float64)
t_max = 2 * np.pi
model = KAN(width=[1, 8, 1], grid=10, k=3,
            grid_range=[0, t_max], seed=42)
model.speed()
t = torch.linspace(0, t_max, 200).reshape(-1, 1).requires_grad_(True)
t0 = torch.zeros((1, 1), requires_grad=True)

def derivative(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True)[0]

def loss_function():
    x = model(t)
    dx = derivative(x, t)
    d2x = derivative(dx, t)
    residual = d2x + x
    x0 = model(t0)
    dx0 = derivative(x0, t0)
    return torch.mean(residual**2) + 10 * (torch.mean((x0 - 1)**2) + torch.mean(dx0**2))

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
for epoch in range(3000):
    optimizer.zero_grad()
    t.grad = t0.grad = None
    loss = loss_function()
    loss.backward()
    optimizer.step()
    if epoch % 300 == 0:
        print(f"Epoch {epoch:5d} Loss = {loss.item():.8e}")

optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200,
                              line_search_fn="strong_wolfe")
def closure():
    optimizer.zero_grad()
    t.grad = t0.grad = None
    loss = loss_function()
    loss.backward()
    return loss
optimizer.step(closure)

t_test = torch.linspace(0, t_max, 1000).reshape(-1, 1)
with torch.no_grad():
    x_pred = model(t_test).numpy().ravel()
t_test = t_test.numpy().ravel()
x_exact = np.cos(t_test)
print(f"RMSE: {np.sqrt(np.mean((x_pred-x_exact)**2)):.8e}")
print(f"Max error: {np.max(np.abs(x_pred-x_exact)):.8e}")
plt.plot(t_test, x_exact, label="Analytical solution")
plt.plot(t_test, x_pred, "--", label="PIKAN solution")
plt.xlabel("Time")
plt.ylabel("Displacement")
plt.legend()
plt.grid()
plt.show()
```

Hyperparameters are illustrative, not validated. Verify PyKAN version and higher-order automatic differentiation support. For van der Pol, replace residual with `d2x - mu * (1 - x**2) * dx + x`. Compare with SciPy `solve_ivp`. For inverse parameter estimation, make `mu = torch.nn.Parameter(torch.tensor(0.5))`, include it in the optimizer and add a measured-data loss. The equation and initial conditions alone generally do not identify unknown mu. RK45 is usually more efficient for simple forward ODEs; PIKANs are interesting for inverse problems and PDEs.

## 3. Exact KA representation of a sphere

For radius $r>0$ centered at the origin:

$$x^2+y^2+z^2=r^2.$$

An implicit scalar field is $f(x,y,z)=x^2+y^2+z^2-r^2$. Negative values are inside, positive outside, zero on the surface.

For three variables the theorem allows seven outer terms, but this particular function needs only one:

$$f(x,y,z)=\Phi(\phi_1(x)+\phi_2(y)+\phi_3(z)),$$

where $\phi_1(t)=\phi_2(t)=\phi_3(t)=t^2$ and $\Phi(u)=u-r^2$. This corresponds to a [3,1,1] KAN. A [3,1] architecture with shared edges is sufficient if we distribute the constant:

$$\boxed{\phi(t)=\frac{t^2}{r^2}-\frac13}$$

$$\boxed{F(x,y,z)=\phi(x)+\phi(y)+\phi(z)=0.}$$

This normalized field equals $f/r^2$. Only one unique univariate function, three evaluations and two additions are needed. For a unit sphere, $\phi(t)=t^2-1/3$. The decomposition is not unique. Cubic B-splines can exactly represent quadratic and linear polynomials on their spline domain with appropriate coefficients.

## 4. Primary implementation: draw the sphere from its implicit KA field

Use Cartesian sampling and marching cubes, not spherical coordinates. This makes the algorithm applicable to other implicit surfaces.

```bash
pip install numpy matplotlib scikit-image
```

```python
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes

r = 1.0
n = 100

def phi(t):
    return (t / r)**2 - 1 / 3

def ka(x, y, z):
    return phi(x) + phi(y) + phi(z)

t = np.linspace(-1.2 * r, 1.2 * r, n)
x, y, z = np.meshgrid(t, t, t, indexing="ij")
f = ka(x, y, z)
h = t[1] - t[0]
vertices, faces, _, _ = marching_cubes(f, level=0.0, spacing=(h, h, h))
vertices += t[0]

fig = plt.figure(figsize=(9, 9))
ax = fig.add_subplot(111, projection="3d")
ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                triangles=faces, cmap="viridis", linewidth=0,
                antialiased=True, alpha=0.9)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_xlim(-1.2 * r, 1.2 * r)
ax.set_ylim(-1.2 * r, 1.2 * r)
ax.set_zlim(-1.2 * r, 1.2 * r)
ax.set_box_aspect((1, 1, 1))
ax.set_title("Kolmogorov-Arnold Representation of a Sphere")

radius = np.linalg.norm(vertices, axis=1)
error = radius - r
print(f"Vertices:      {len(vertices):,}")
print(f"Triangles:     {len(faces):,}")
print(f"RMSE:          {np.sqrt(np.mean(error**2)):.8e}")
print(f"Maximum error: {np.max(np.abs(error)):.8e}")
plt.tight_layout()
plt.show()
```

The representation is exact; mesh errors arise from discretization, interpolation and floating point. Grid sizes 25, 50, 100, 200, 400 imply 15,625; 125,000; 1,000,000; 8,000,000; 64,000,000 field samples respectively. Consider sparse meshgrid or broadcasting to reduce memory. Marching cubes may internally use float32. Test convergence rather than assuming it.

A cross section at height z has radius $\sqrt{r^2-z^2}$ for $|z|\le r$. Earlier interactive illustrations were idealized renderings, not outputs of the Python program.

## 5. Generalize to superellipsoids

Change only the edge function:

```python
p = 4.0

def phi(t):
    return np.abs(t / r)**p - 1 / 3
```

The surface becomes $|x|^p+|y|^p+|z|^p=r^p$, for $p>0$. Explore p=0.5 (concave), 1 (octahedron), 2 (sphere), 4 (rounded cube), 8 and 32 (increasingly cube-like). Very sharp features require adequate sampling. Other additive implicit surfaces include ellipsoids, cylinders, cones and hyperboloids; they may require different edge functions per axis.

## 6. Train a KAN to approximate the sphere field

```python
import torch
from kan import KAN, create_dataset

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
r = 1.0

def sphere(p):
    x, y, z = p[:, [0]], p[:, [1]], p[:, [2]]
    return x**2 + y**2 + z**2 - r**2

dataset = create_dataset(sphere, n_var=3, ranges=[-1.5, 1.5],
                         train_num=2000, test_num=1000)
model = KAN(width=[3, 1, 1], grid=5, k=3, seed=42)
model.fit(dataset, opt="LBFGS", steps=100, update_grid=True)
model.plot()
model.auto_symbolic(lib=["x", "x^2", "x^3", "sin", "cos", "exp"])
formula, variables = model.symbolic_formula()
print(formula[0])
```

Ideal edges are three quadratics and a linear outer function; offsets and scales need not match because decomposition is nonunique. This example uses labeled field values, not merely surface points. Symbolic recovery and convergence are unverified.

### Optional from-scratch NumPy/SciPy implementation

Use `scipy.interpolate.BSpline` to define a shared edge function $\phi(t)=\sum_k c_k B_k(t)$. For labeled field samples, construct the design matrix with rows $B_k(x_i)+B_k(y_i)+B_k(z_i)$ and solve linear least squares for coefficients. Use the normalized target field. Compare learned edge and reconstructed surface with exact values. This is a restricted shared-edge KAN, not a general multilayer implementation. Surface-only zero labels admit the trivial zero solution; use nonzero anchors, signed field labels, or suitable geometric constraints.

## 7. Geometric PIKAN extension

The sphere signed distance function is

$$d(x,y,z)=\sqrt{x^2+y^2+z^2}-r.$$

Its KA inner functions are squares, and outer function is $\sqrt{u}-r$. It satisfies the Eikonal equation $\|\nabla d\|^2=1$ away from the origin. A loss can combine mean squared Eikonal residual with mean squared predicted distance at known surface points. Additional sign or distance constraints are needed to select the desired signed solution. This is an optional extension to point-cloud reconstruction, not required for the initial sphere demo.

## 8. Codex implementation instructions

Implement the primary exact KA sphere visualization in the QIS101 repository. First inspect the existing repository structure, dependency conventions, naming, plotting styles and suitable lesson location. Do not assume a session number. Prefer a readable standalone Python example consistent with existing teaching code. Keep the univariate edge function and additive field function explicit. Do not substitute a spherical-coordinate parameterization for the primary Cartesian marching-cubes demonstration.

- Validate positive radius, positive exponent and adequate grid resolution if exposed as parameters.
- Follow existing project formatting, linting and dependency conventions; avoid unrelated changes.
- Add numerical validation of radial RMSE and maximum absolute error for p=2, and field residual for general p.
- Test multiple radii and resolutions, check mesh bounds, finite values and equal axis aspect.
- Use a headless Matplotlib backend for automated smoke tests where appropriate.
- Consider a separate superellipsoid example or parameterized extension; keep the introductory example simple.
- Treat PyKAN and PIKAN experiments as optional follow-up examples, not mandatory dependencies for the primary demo.
- Report actual measured errors, runtime, dependency versions, test results and changed files. Do not present illustrative plots as measured results.
- Preserve existing PowerPoint slides and annotations; do not modify slides without explicit authorization.

## 9. References

- Liu et al., KAN: Kolmogorov–Arnold Networks: https://arxiv.org/abs/2404.19756
- KANs Meet Science: https://arxiv.org/abs/2408.10205
- PyKAN: https://github.com/KindXiaoming/pykan
- Raissi et al., Physics-informed neural networks: https://doi.org/10.1016/j.jcp.2018.10.045
- Comparative study: https://arxiv.org/abs/2406.02917
- PIKAN-related paper cited in discussion: https://arxiv.org/abs/2406.11045 (verify bibliographic details before publication)
- Review cited in discussion: https://doi.org/10.1016/j.cosrev.2026.100991 (verify before publication)
- Marching cubes API: https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes

No repository files were accessed or modified in preparing this handoff. All code is proposed, not execution-verified.
