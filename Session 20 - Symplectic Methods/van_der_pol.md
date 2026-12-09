# QIS101 Lab: Krylov–Bogoliubov Averaging and the van der Pol Oscillator

**Companion notebook:** `van_der_pol.ipynb`\
**Audience:** high school students familiar with sine waves, derivatives, and basic Python\
**Software:** Python, NumPy, and Matplotlib

## What you will learn

By the end of this lab, you should be able to:

1. Explain why an oscillator can grow when it is quiet and shrink when it is loud.
2. Distinguish an exact solution, a numerical solution, and an approximate analytical solution.
3. Predict the amplitude of a weakly nonlinear oscillation without calculating every individual cycle.
4. Compare a Krylov–Bogoliubov (KB) prediction with a numerical solution.
5. Explain why the approximation becomes less reliable when the nonlinearity is strong.

> **Language note:** “Oscillator” means a system that repeatedly moves or changes back and forth. A swinging pendulum, a vibrating spring, and a changing voltage in an LC circuit are examples. “Nonlinear” means that doubling the motion does not necessarily double every force or effect.

## 1. Begin with an ordinary oscillator

Imagine a mass attached to a spring. In convenient units, its position (x(t)) obeys

\[
\frac{d^2x}{dt^2}+x=0.
\]

The first derivative, (dx/dt), is velocity. The second derivative, (d^2x/dt^2), is acceleration. The equation says that acceleration points back toward the center: (d^2x/dt^2=-x).

We **can solve this equation exactly**:

\[
x(t)=A\cos(t+\phi).
\]

Here (A) is the amplitude, the greatest distance from the center, and (phi) sets where in the cycle the motion starts. Once the oscillator starts, (A) stays the same. Its period is (2\pi\) time units. For example, if (x(0)=A) and its initial velocity is zero, then (\phi=0).

This is our reference case: perfectly smooth sinusoidal motion with no gain or loss of energy.

## 2. What is the van der Pol oscillator?

The van der Pol oscillator changes the equation to

\[
\frac{d^2x}{dt^2}+x=\mu(1-x^2)\frac{dx}{dt},
\qquad \mu>0.
\]

The parameter (\mu\) says how strongly the nonlinear effect acts. The new term depends on *both* position and velocity. It behaves like a damping mechanism whose sign changes with position:

- Near the center, where \(|x|<1\), the factor \(1-x^2\) is positive. The new term tends to **add** energy: a small oscillation grows.
- Farther from the center, where \(|x|>1\), that factor is negative. The new term tends to **remove** energy: an overly large oscillation shrinks.

An important subtlety: those statements describe what happens *locally*. An oscillation spends parts of each cycle near and far from the center. We must average the gain and loss over a **whole cycle** to determine whether its overall amplitude grows or shrinks.

Such a system is **self-excited**: it can maintain a repeating motion because its active element supplies energy at small amplitudes and limits the growth at large amplitudes. Van der Pol introduced this kind of model while studying electrical oscillations. The equation also serves as a general mathematical model of a stable repeating cycle, called a **limit cycle**.

### Why there is no ordinary “classical solution” here

For \(\mu=0\), the exact cosine solution above applies. For a general nonzero \(\mu\), the van der Pol equation does **not** have a simple elementary expression such as one cosine formula that gives \(x(t)\) for arbitrary starting conditions. We can still study it in two useful ways:

1. **Numerically:** take many short time steps to approximate the full motion.
2. **Analytically, but approximately:** use KB averaging to derive a simpler formula for the slowly changing amplitude when \(\mu\) is small.

Both methods approximate the answer, but they answer different questions. A well-resolved numerical calculation shows the detailed waveform. KB averaging helps explain its long-term behavior with one short equation.

## 3. Numerical solution: follow the motion step by step

A computer integrator prefers two first-order equations to one second-order equation. Define velocity \(v=dx/dt\). Then

\[
\frac{dx}{dt}=v,
\qquad
\frac{dv}{dt}=-x+\mu(1-x^2)v.
\]

At a particular moment, knowing \(x\) and \(v\) lets us calculate how both are changing. The notebook's `oscillator_rhs` function implements these two equations.

The program uses **fourth-order Runge–Kutta**, usually called RK4. If the present state is \(\mathbf y=(x,v)\), RK4 samples the rate of change at the start, at two estimated midpoints, and at the estimated end of a short interval \(\Delta t\):

\[
\begin{aligned}
\mathbf k_1&=f(\mathbf y),\\
\mathbf k_2&=f(\mathbf y+\tfrac{\Delta t}{2}\mathbf k_1),\\
\mathbf k_3&=f(\mathbf y+\tfrac{\Delta t}{2}\mathbf k_2),\\
\mathbf k_4&=f(\mathbf y+\Delta t\mathbf k_3),\\
\mathbf y_{\text{next}}&=\mathbf y+\tfrac{\Delta t}{6}(\mathbf k_1+2\mathbf k_2+2\mathbf k_3+\mathbf k_4).
\end{aligned}
\]

This is a weighted estimate of how the state changes during the step. In the supplied notebook, \(\Delta t=0.02\). RK4 is **numerical**, not an exact closed-form solution: it introduces a small step-size error. A smaller step usually reduces that error, while requiring more calculations.

## 4. Krylov–Bogoliubov's shortcut: track the envelope

When \(\mu\) is small, the waveform looks roughly like a cosine, but its amplitude changes slowly. Write

\[
x(t)\approx r(t)\cos(t+\phi(t)).
\]

Here \(r(t)\) and \(\phi(t)\) change much more slowly than the cosine oscillates. Picture a rapidly vibrating string whose overall loudness rises gradually: KB averaging follows the *loudness* rather than describing every vibration individually.

The method averages the nonlinear term over one nearly sinusoidal cycle. Rapid positive and negative variations mostly cancel; the small net effect on amplitude remains. For this equation, the first-order result is

\[
\boxed{\frac{dr}{dt}\approx\frac{\mu r}{2}\left(1-\frac{r^2}{4}\right).}
\]

To this order the extra phase drift is zero. That **does not** mean the true oscillation always has exactly the ordinary oscillator's frequency: corrections can appear at higher order and become noticeable over long times.

### Where does the number 2 come from?

We can see the key step using the ordinary oscillator's energy-like quantity,

\[
E=\frac{x^2+v^2}{2}.
\]

Differentiate it, then use the van der Pol equation:

\[
\frac{dE}{dt}=xv+v\frac{dv}{dt}
=\mu(1-x^2)v^2.
\]

For one approximately sinusoidal cycle, let \(x\approx r\cos\theta\) and \(v\approx-r\sin\theta\). Hold \(r\) nearly constant *during that one cycle*. The cycle averages are

\[
\langle\sin^2\theta\rangle=\frac12,
\qquad
\langle\cos^2\theta\sin^2\theta\rangle=\frac18.
\]

Therefore the **average** energy change is

\[
\left\langle\frac{dE}{dt}\right\rangle
\approx\mu r^2\left(\frac12-\frac{r^2}{8}\right).
\]

Since the nearly sinusoidal oscillator has \(E\approx r^2/2\), we also have \(dE/dt\approx r\,dr/dt\). Dividing by \(r\) (for \(r>0\)) gives the boxed amplitude equation. Its nonzero balance point satisfies \(1-r^2/4=0\), so **\(r=2\)**. At that amplitude, energy added during part of a cycle balances energy removed during the rest.

> **Careful with the word “amplitude”:** The notebook plots \(\sqrt{x^2+v^2}\) as a numerical proxy for amplitude. For a perfect cosine it equals \(r\). For a nonlinear waveform it wiggles within each cycle. KB's \(r(t)\) is a *smooth, averaged envelope*, so those wiggles are expected rather than a programming error.

## 5. Solve the simpler amplitude equation

If the starting amplitude is \(r_0>0\), the averaged equation has the solution

\[
\boxed{r(t)\approx\frac{2}{\sqrt{1+\left(4/r_0^2-1\right)e^{-\mu t}}}.}
\]

The notebook's `averaged_amplitude` function evaluates this formula. Try its limiting cases mentally:

- At \(t=0\), the formula gives \(r_0\).
- If \(0<r_0<2\), the amplitude rises toward 2.
- If \(r_0>2\), the amplitude falls toward 2.
- As \(t\) becomes large, \(e^{-\mu t}\) approaches zero, and \(r(t)\) approaches 2.

The larger \(\mu\) is, the more quickly the formula predicts the approach to 2. But the formula was derived assuming \(\mu\) is **small**: do not assume that increasing \(\mu\) indefinitely makes this prediction more accurate.

There is one special starting state: if **both** \(x(0)=0\) and \(v(0)=0\), the oscillator remains exactly at rest. The displayed formula divides by \(r_0^2\), so it is only used for \(r_0>0\).

## 6. Run the lab

Save this file next to `van_der_pol.ipynb`. Open that notebook in VS Code or JupyterLab, select the `qis101` Python kernel, and run its cells in order.

If NumPy or Matplotlib is missing from your course environment, install them into that environment first. Cell 05 opens one figure with four panels. It simulates two starting amplitudes with \(\mu=0.10\):

| Starting amplitude | KB prediction | What to look for |
| --- | --- | --- |
| \(r_0=0.5\) | Grows toward 2 | The waveform expands inside the predicted envelopes. |
| \(r_0=3.0\) | Shrinks toward 2 | The waveform contracts toward the predicted envelopes. |

The **left-hand panels** plot \(x(t)\), with the positive and negative KB envelopes \(\pm r(t)\). The **right-hand panels** compare the numerical radius \(\sqrt{x^2+v^2}\) with the smooth KB amplitude and the predicted level \(r=2\).

### Match the notebook cells to the ideas

Each numbered notebook cell has a preceding Markdown explanation.

| Notebook cell | Purpose |
| --- | --- |
| Cell 01 | Imports NumPy and Matplotlib. |
| Cell 02 | Defines the differential equation and RK4 step. |
| Cell 03 | Evaluates the KB amplitude formula. |
| Cell 04 | Steps through time and records numerical position and radius. |
| Cell 05 | Plots the two starting conditions and their predictions. |
| Cell 06 | Changes the nonlinearity and compares a new numerical run with KB. |

## 7. Investigate: when does averaging work?

Change the `experiment_mu` setting in Cell 06 to \(0.03\), \(0.5\), and \(1.0\), running the cell each time. Keep `initial_amplitude = 0.5` for a fair comparison.

Record your observations:

| \(\mu\) | Do the envelopes follow the waveform closely? | Does the radius wiggle strongly? | Is the waveform roughly sinusoidal? |
| --- | --- | --- | --- |
| 0.03 | | | |
| 0.10 | | | |
| 0.50 | | | |
| 1.00 | | | |

**Questions**

1. Why does an oscillation beginning at \(r_0=0.5\) grow, while one beginning at \(r_0=3\) shrinks?
2. In the energy calculation, why must we average over a whole cycle instead of judging the sign of \(1-x^2\) at a single instant?
3. For which tested \(\mu\) does the KB approximation appear most reliable? Explain using its slow-change assumption.
4. Can the numerical radius \(\sqrt{x^2+v^2}\) wiggle even if the KB amplitude is smooth? Explain.
5. How would decreasing the RK4 step size help you tell *numerical error* apart from *averaging error*?
6. **Challenge:** Substitute \(r=2\) into the averaged equation. Then imagine starting at \(r=2.1\): what sign does \(dr/dt\) have, and what does that say about stability?

## 8. What to take away

The direct numerical solution calculates a detailed path by taking thousands of short steps. KB averaging replaces that rapidly varying problem with a much simpler equation for a slowly changing quantity. It predicts *why* small oscillations grow, large ones shrink, and a stable cycle forms near amplitude 2. Checking that prediction against the numerical result is an example of a central scientific computing habit: **derive, compute, compare, and examine the limits of an approximation**.

### Further reading

- [Encyclopedia of Mathematics: Krylov–Bogoliubov method of averaging](https://encyclopediaofmath.org/wiki/Krylov-Bogolyubov_method_of_averaging)
- [Joint Institute for Nuclear Research: Nikolay Bogoliubov](https://www.jinr.ru/posts/remembering-founding-fathers-nikolay-nikolaevich-bogoliubov/)
