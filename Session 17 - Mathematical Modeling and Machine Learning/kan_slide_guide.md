# Session 17 slide-authoring guide · KA sphere and van der Pol PIKAN

Add two instructor-led demonstrations to **Mathematical Modeling and Machine Learning**. By the end, students should be able to derive a sphere from three identical one-variable functions, and explain how a differential equation can train the functions in a network when no trajectory measurements are supplied.

## Placement and source material

Use the authoritative [Session 17 class deck](<../../qis101-admin/slides/Session 17 - Mathematical Modeling and Machine Learning.pptx>). Insert the labs after **The Algorithm is in the Matrix** (currently slide 228), before the first **Session 17 – Now You Know…** (currently slide 229). That transition starts with the students’ question about what a network stores. The sphere gives them an edge function they can read, and the oscillator gives them two edges they can train.

Extend **Session 17 – Topics – Part 3 of 3** (currently slide 172). If the list is full, use its continuation layout. Suggested bullets are “Derive a sphere from three one-variable functions” and “Train a network from the van der Pol equation and check its trajectory”. Add the two outcomes in teaching order to the recap immediately before the tasks. Keep the established three syllabus parts.

Follow the [course instructions](../AGENTS.md) and [presentation standard](<../QIS101 Presentation Standard.md>). Work in the Session 17 subfolder of `qis101-admin/slides/codex_intermediate_files/`. Start with the authoritative deck or a revision containing later instructor edits, and save a recoverable pre-edit copy there. Use the session’s existing master and 4:3 canvas. Session 20 slide 20 is the reference for explanatory math and slide 18 for figures. Session 20’s averaging lab uses the same oscillator with a different modeling objective. Use the Session 17 scripts linked below for all source, plots and numerical claims.

Run the initial demonstrations with the QIS101 interpreter from the Session 17 folder.

```powershell
uv run python ka_sphere.py
uv run python pikan_vdp.py
```

## Lab 1 · Draw a sphere from a KA field

Use [ka_sphere.py](ka_sphere.py). Ask **What would each Cartesian coordinate have to contribute for their sum to vanish exactly on the sphere?**

The Kolmogorov–Arnold representation theorem gives a continuous function on a three-dimensional unit cube a representation with up to seven outer terms. Each term applies a one-variable function to a sum of one-variable functions. For the sphere field, students can construct one such term directly. Its polynomial formula also holds beyond the cube.

| Proposed slide title | What to show and reveal |
| --- | --- |
| From weights to functions | Recall one weighted input to a neuron from the XOR example. Draw a native diagram with three incoming edges labeled with a function and one sum node. Explain that a KAN layer applies a univariate function on each edge and sums at the receiving node. |
| Three squares and one outer function | Start with the sphere equation. Use one click for the three inner squares, then one for the outer function that subtracts the radius squared. Label the widths [3, 1, 1]. Negatives lie inside the sphere and positives outside. |
| Share the constant across the edges | Divide the implicit field by the radius squared. Ask where the constant −1 could go, then reveal three contributions of −1/3. Label the resulting architecture [3, 1]. The same quadratic is evaluated three times. Its formula follows from geometry and requires no training. |
| Open ka_sphere.py | Orient students to `phi`, `sphere_field` and `sphere_mesh`. Capture the first two functions at reading size. Reveal the shared edge first and the sum second. |
| View ka_sphere.py | Capture `sphere_mesh` from the Cartesian axis through `grid.contour`. Advance from grid samples to the scalar field to the zero isosurface. Explain that marching cubes interpolates zero crossings on grid edges and connects them into triangles. Split the excerpt if needed for projection. |
| Run ka_sphere.py | Pair the axis probe with its terminal values. Pause before revealing the value at one radius. Then show the convergence table alongside the code computing radial error. Students should identify which quantity changes when the grid is refined. |
| Run ka_sphere.py | Show the actual finest-grid sphere at equal axis scales. Identify one mesh vertex and explain how its distance from the origin was checked. The algebraic surface is exact. The triangles approximate it. |

**Native equation inputs.** Paste each line into its own Microsoft 365 equation in LaTeX mode. On the derivation slide, reveal the implicit field before substituting the inner and outer functions. Use the last two lines on the following slide and ask students to identify the zero level.

```latex
x^2+y^2+z^2=r^2
f(x,y,z)=x^2+y^2+z^2-r^2
g(t)=t^2
\Phi(u)=u-r^2
f(x,y,z)=\Phi\left(g(x)+g(y)+g(z)\right)
\phi(t)=\frac{t^2}{r^2}-\frac{1}{3}
F(x,y,z)=\phi(x)+\phi(y)+\phi(z)=\frac{f(x,y,z)}{r^2}
```

The displayed mesh is the level set $F=0$. For a unit sphere, the x-axis probes at 0, 1 and 1.2 give −1, 0 and 0.44. In the convergence table, RMSE is the root mean square of the vertex radius minus the prescribed radius. The maximum is the largest absolute value of that difference.

| Grid points per axis | Triangles | Radial RMSE | Maximum radial error |
| ---: | ---: | ---: | ---: |
| 25 | 3,644 | 8.6655 × 10⁻⁴ | 1.2473 × 10⁻³ |
| 50 | 15,644 | 2.2025 × 10⁻⁴ | 2.9998 × 10⁻⁴ |
| 100 | 64,172 | 5.3336 × 10⁻⁵ | 7.3516 × 10⁻⁵ |

## Lab 2 · Train a PIKAN on the van der Pol equation

Use [pikan_vdp.py](pikan_vdp.py). Begin with **How could we score a proposed trajectory before we know the solution?** Carry that question from the equation through the residual and save the RK45 overlay for the end.

| Proposed slide title | What to show and reveal |
| --- | --- |
| A law for the motion | Begin with restoring acceleration −x. Add the velocity-dependent term. For positive μ, this term reinforces motion when the displacement magnitude is below one and opposes it above one. Give the initial state and interval. Ask what acceleration the law requires at the initial state (−2). |
| Two trainable functions of one variable | Draw the chain time → inner time coordinate → displacement, with the widths [1, 1, 1]. The first edge stretches or compresses the time scale. The second is a smooth piecewise cubic curve controlled by coefficients. Each node has one incoming edge in this small network. |
| Open pikan_vdp.py | Orient students to `trajectory`, `residual`, `train` and the comparison in `main`. Show the constants that set μ = 1 and the final time to 7. |
| View pikan_vdp.py | Capture the inner edge in `trajectory`. Reveal the normalized time, the adjustable parameter and the endpoint values. The parameter bounds keep the mapping increasing. Then show the clamped spline and its identical first two controls, which fix the initial position and zero initial velocity throughout training. |
| Differentiate the composed edges | Work through velocity and then acceleration. Point out the second acceleration term that appears because the inner time scale can change. Follow with a **View pikan_vdp.py** excerpt of `slope`, `velocity` and `acceleration`. |
| An equation supplies the training signal | Substitute the proposed position, velocity and acceleration into the van der Pol equation. A zero residual at a time means the proposed motion obeys the law there. Show the mean squared residual over the chosen times. |
| View pikan_vdp.py | Pair the expression in `residual` with the `least_squares` call in `train`. Identify 161 collocation times (times where the equation is enforced), 40 spline intervals and 42 adjustable parameters. The cosine initializes the controls from the undamped oscillator. The optimizer receives times and knots, with no measured positions. |
| Run pikan_vdp.py | Show the printed training and midpoint RMS values beside the code that computes them. The midpoint test samples between training times. Then reveal the initial-state check. Keep equation residual and trajectory error separately labeled. |
| View pikan_vdp.py | Show `solve_ivp` after `train()` in `main`. Use the identical initial state and μ. Show the subtraction that produces displacement error and the statement that prints its RMSE. |
| Run pikan_vdp.py | Capture the actual displacement overlay and phase portrait. Show the legend, both axis labels and the initial-state marker. If either panel becomes too small, put the panels on consecutive Run slides. Pair the nearly coincident curves with the measured maximum error so students can judge the difference quantitatively. |

**Native equation inputs.** Use the first two lines with the physical model, the next three with the edges, and the derivative equations on the chain-rule slide. A prime on $S$ denotes differentiation with respect to its input $u$. A dot denotes a time derivative.

```latex
\ddot{x}-\mu\left(1-x^2\right)\dot{x}+x=0
x(0)=2,\quad\dot{x}(0)=0
s=\frac{t}{T},\quad T=7
u=s+a s\left(1-s\right)
\hat{x}(t)=S(u)=\sum_{j=0}^{42}c_j B_j(u)
\dot{\hat{x}}=S'(u)\dot{u}
\ddot{\hat{x}}=S''(u)\dot{u}^2+S'(u)\ddot{u}
R(t)=\ddot{\hat{x}}-\mu\left(1-\hat{x}^2\right)\dot{\hat{x}}+\hat{x}
L=\frac{1}{N}\sum_{i=1}^{N}R(t_i)^2
```

With 40 intervals, the spline has 43 controls. The first two equal 2, leaving 41 trainable controls and one trainable time-scale parameter. SciPy minimizes half the sum of squared residuals, which has the same minimizers as the mean square shown above. The terminal reports the square root of the mean square.

| Quantity to check in the fresh run | Measured value |
| --- | ---: |
| Training residual RMS, initial → fitted | 3.5034 → 0.031494 |
| Residual RMS at the 160 intervening midpoints | 0.036378 |
| Initial position and velocity | 2.000000 and 0.000000 |
| Displacement RMSE against RK45 on 1,001 times | 0.0010985 |
| Maximum absolute displacement error | 0.0025984 |

These are example measurements for μ = 1 on $0\le t\le7$. The headless script runs took approximately 0.91 s for the sphere and 1.12 s for the oscillator, including interpreter startup. The course environment used Python 3.13.18, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2, PyVista 0.49.1 and VTK 9.7.1. Rerun before capture and use the values actually displayed.

## PyTorch examples for both labs

Use the same QIS101 interpreter for the PyTorch examples. `uv sync --locked` installs the project dependencies. Python imports PyTorch as `torch` and imports the `KAN` class from `kan`, supplied by the `pykan` distribution. The measured examples below use CPU PyTorch 2.15.0 and PyKAN 0.2.8. [PyKAN package and import examples](https://pypi.org/project/pykan/0.2.8/)

Run from Session 17. Each command trains its own network.

```powershell
uv run python kan_fit.py --composition
uv run python kan_fit.py --symbolic
uv run python torch_oscillator.py --harmonic
uv run python torch_oscillator.py
```

### Lab 1 · Learn the edges from field values

Use [kan_fit.py](kan_fit.py). Introduce the composition example when the class first sees a KAN. Place the learned sphere immediately after the exact sphere so that students recognize the three inner edges and one outer edge.

| Proposed slide title | What to capture and reveal |
| --- | --- |
| View kan_fit.py | Show `composed_function` with its sine, square and exponential. Ask students to sketch the [2, 1, 1] network before revealing the two inner functions and the outer function. Show `create_dataset`, the network width and the L-BFGS fit. |
| Run kan_fit.py | Show the `--composition` command, its held-out error and the predicted field. Point to the identity line on the scatterplot. Every dot represents a point excluded from training. |
| View kan_fit.py | Switch to the unit-sphere target. Show how the script labels 2,000 Cartesian points throughout the cube, including the interior and exterior. If all training points lay on the surface, a network returning zero everywhere could fit every label. |
| Run kan_fit.py | Show the `--symbolic` run. Reveal the learned zero contour on the equatorial slice, then its exact unit-circle overlay. Compare field RMSE on the 1,000 held-out points with the earlier radial error on mesh vertices. They measure different quantities. |
| Check kan_fit.py | Reveal the three quadratic edge selections, the linear outer edge and the rounded symbolic expression. Show the symbolic model’s separately measured error. Optionally run `--composition --symbolic` to discuss how a plausible formula can be less accurate than a spline. |

The unit-sphere run gave a spline field RMSE of **3.95 × 10⁻⁵**. PyKAN selected a candidate that rounds to $x^2+y^2+z^2-1$ and gave **2.29 × 10⁻⁶** symbolic field RMSE using its unrounded coefficients. The composition gave **7.37 × 10⁻³** spline RMSE. With symbolic search enabled, it selected a quadratic outer edge and its RMSE increased to **0.128**. Keep those two results labeled when showing a candidate expression.

### Lab 2 · Differentiate a PyKAN trajectory with PyTorch

Use [torch_oscillator.py](torch_oscillator.py) after introducing the oscillator residual. The script implements a [1, 8, 1] cubic-spline PyKAN. This is a second implementation of the physical problem. Its network width, parameterization and optimizer differ from the SciPy lab.

| Proposed slide title | What to capture and reveal |
| --- | --- |
| View torch_oscillator.py | Begin with `displacement`. At zero time the envelope and its derivative vanish. The trial trajectory therefore starts at the chosen position with zero velocity for every set of network parameters. |
| View torch_oscillator.py | Reveal the two calls to `derivative` and the residual. Each time sample passes independently through the network, so differentiating the sum gives one derivative per sample. `create_graph=True` allows differentiation through the velocity and acceleration during training. |
| View torch_oscillator.py | In `train`, follow the 129 collocation times through the growing time windows, Adam updates and final full-interval L-BFGS pass. Locate where the optimizer receives the mean squared equation residual. |
| Run torch_oscillator.py | Begin with `--harmonic`. Use the cosine reference to check displacement and the negative sine to check velocity. Reveal the initial-state check and the midpoint residual before the overlay. |
| Run torch_oscillator.py | Run the default van der Pol case. Identify the nonlinear damping term, compare the displacement trace and phase portrait against RK45, and reveal the maximum displacement error. The reference trajectories enter only after training. |

| CPU check | Harmonic oscillator | Van der Pol oscillator |
| --- | ---: | ---: |
| Initial position, initial velocity | 1, 0 | 2, 0 |
| RMS residual between training times | 1.33 × 10⁻³ | 7.26 × 10⁻³ |
| Displacement RMSE on 1,001 times | 7.00 × 10⁻⁵ | 4.30 × 10⁻⁴ |
| Maximum displacement error | 1.12 × 10⁻⁴ | 1.08 × 10⁻³ |

Allow approximately 15 seconds per training demonstration on the tested workstation. Rerun each command in the review workspace before capturing it. Use the measured terminal and figure from that command together. 

## Build and acceptance checks

1. Copy native explanatory and output layouts. Retain the 32 pt centered title, 24 pt Calibri body, hanging bullets, 12 pt after and 0.9 multiple line spacing. Use 20 pt second-level bullets. Keep black prose and choose short phrases for emphasis by meaning. Set editable display mathematics in Cambria Math at 24 pt. Use the course convention for final punctuation on bullets and callouts.
2. These are runnable script demonstrations. Use exact filenames including `.py` and a one-line title. Color only the bold action verb: blue **Open/View**, green **Run**, purple **Check**. Copy the native Session 05 slide 9 “DO NOT edit this code” object and its animation when a demonstration callout is needed.
3. Tell the instructor immediately before taking desktop control. In a separate review workspace, open the scripts under the class VS Code profile, selected QIS101 interpreter and **Dark Modern** theme. Preflight actual source and filenames against the course cSpell dictionary, resolve diagnostics with extensions enabled, check the Problems panel, and inspect every captured line. Run the scripts from the integrated terminal and capture the actual plot windows. Check screenshot signatures, use the matching extensions, reopen saved crops, preserve aspect ratio and keep all axes, legends and the page number visible.
4. Use intact template arrow-and-number groups and native unfilled highlights. Position each arrow tip beside its exact expression and align its shaft with the highlight midpoint. Give highlights on one line the same height and center. Prefer 1 pt outlines, with 1.5 pt the maximum. Use one click per teaching point. Follow the Session 05 slide 15 arrow and red rectangle pattern, including the automatic zero-delay rectangle wipe. Preserve each copied initial image entrance, trigger, timing and transition.
5. Render the reference and new slides at equal size. Compare title width, equations, bullet indents, plot labels, margins and page numbers. Replay every build from the preceding slide through the last arrow in installed PowerPoint. Verify native group bounds, animations and destination slides after saving. Close the review windows, release desktop control and tell the instructor when mouse and keyboard work is finished. Keep captures, renders and the verified revision in the Session 17 intermediate folder. On approved finalization, follow the course’s canonical-deck and OneDrive hash-verification procedure.

For background on learnable edge functions and the numerical APIs used here, see the [original KAN paper](https://arxiv.org/abs/2404.19756), [SciPy B-splines](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html) and [PyVista contour methods](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.contour).
