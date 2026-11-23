# How an integral gives a continued fraction for π

The third example in [gen_cf.py](gen_cf.py), labeled "Integral-based", uses this tuple:

```python
(fmpq(64, 21), 32, 1225, 9800, 0, 70, 245)
```

The Biersach tuple above it, `(2, 8, 4, 8, 0, 4, 2)`, is built from small whole numbers. This one looks as if 64/21, 1225, and 9800 were pulled out of a hat. They were not. This note derives all seven entries by hand.

The question behind it is simple. The Biersach fraction needs 24 steps to get within $10^{-18}$ of π. Can we keep the same kind of rule, quadratic numerators and linear denominators, and get there in fewer steps? The answer is yes: this tuple needs 21.

## What you need to know first

- **From the Session 04 slides:** what a generalized continued fraction (GCF) is, and that the script stores one as the seven numbers $(a_0,b_0,A,B,C,D,E)$.
- **From calculus:** an integral is an area. The fundamental theorem of calculus says the integral of a derivative $F'$ from $a$ to $b$ equals $F(b)-F(a)$. You also need the power rule, the product rule, and the chain rule.
- **From trigonometry:** $\sin^2\theta+\cos^2\theta=1$, $\cos(2\theta)=1-2\sin^2\theta$, and $\sin(\pi/4)=\cos(\pi/4)=1/\sqrt2$.

One tool may be new: integration by parts. Step 3 builds it from the product rule before using it.

## The plan

Each step answers one question, and its answer is the input to the next step.

| Step | Question | What we get |
| ---: | --- | --- |
| 1 | What does the Biersach fraction look like with its common factors removed? | $\pi=2+4R$, where $R$ is a simpler fraction |
| 2 | Is there an area equal to $R$? | A family of areas $I_0,I_1,I_2,\ldots$ with $R=I_1$ |
| 3 | How is π tied to the other areas in the family? | $\pi=\dfrac{64}{21}+\dfrac{32}{35}I_4$ |
| 4 | How can one area become a whole list of related areas? | The list $J_0,J_1,J_2,\ldots$ with $J_0=I_4$ |
| 5 | What equation ties each $J$ to its two neighbors? | $nJ_{n-1}=(2n+9)J_n+(n+9)J_{n+1}$ |
| 6 | How does that equation become a continued fraction? | A continued fraction for $I_4$, and so for π |
| 7 | How do we turn it into whole numbers for Python? | The seven entries of the tuple |
| 8 | Does the program compute what we derived? | Two depths checked by hand |
| 9 | Do the estimates really close in on π? | A bound on the error at every depth |
| 10 | How much did we gain? | 21 steps where Biersach needs 24 |

Several letters do different jobs along the way. Come back to this table whenever one of them is unclear.

| Symbol | Meaning | Introduced in |
| --- | --- | ---: |
| $n$ | Which level of the continued fraction we are on | Step 1 |
| $R$ | The part of the Biersach fraction below its first numerator | Step 1 |
| $m$ | Which area in the family we choose. The tuple uses $m=4$ | Step 2 |
| $I_m$ | The area under $(2\sin^2\theta)^m$ from 0 to $\pi/4$ | Step 2 |
| $S_m$ | The same area without the factor $2^m$ | Step 3 |
| $x$, $Q(x)$, $r$ | A new variable, the polynomial $1-2x-x^2$, and the number $\sqrt2-1$ | Step 4 |
| $J_n$ | The area under $x^nQ(x)^{7/2}$ from 0 to $r$ | Step 4 |
| $T_n$ | The part of the fraction that stopping at depth $n$ leaves out | Step 9 |

## 1. Start with the Biersach fraction

A generalized continued fraction is a fraction whose denominator contains another fraction, whose denominator contains another, and so on:

$$
a_0+\frac{b_0}{a_1+\dfrac{b_1}{a_2+\dfrac{b_2}{a_3+\cdots}}}
$$

The script reads a tuple in the order $(a_0,b_0,A,B,C,D,E)$. The first two entries are starting values. The last five are the coefficients of two rules that generate every later term:

$$
a_n=Dn+E,\qquad b_n=An^2+Bn+C\qquad(n\ge1).
$$

**Depth** counts how many denominators we keep. The slides call this the step number. At depth zero the estimate is just $a_0$. At depth one it is $a_0+b_0/a_1$. The estimate at each depth is called a **convergent**.

Notice the offset in the subscripts. The numerator that comes into play at depth one is $b_0$. The first numerator made by the rule, $b_1$, comes into play at depth two.

The Biersach tuple is $(2,8,4,8,0,4,2)$. It starts at $a_0=2$ with first numerator $b_0=8$, and its rules are $a_n=4n+2$ and $b_n=4n^2+8n$. At $n=1$ they give $a_1=6$ and $b_1=12$. At $n=2$ the next denominator is $a_2=10$. That is everything we need for two estimates:

$$
\text{Depth 1:}\quad 2+\frac86=\frac{10}{3}=3.3333\ldots
$$

$$
\text{Depth 2:}\quad 2+\frac{8}{6+12/10}
=2+\frac{8}{36/5}
=2+\frac{10}{9}
=\frac{28}{9}=3.1111\ldots
$$

The first estimate is above π and the second is below it.

**Remove the common factors.** A fraction keeps its value when its top and bottom are multiplied or divided by the same number. We will call this the *scaling rule*, and we will need it again in step 7. Apply it at depth two: divide the top, 8, and the whole bottom, $6+12/10$, by 2. Half of $6+12/10$ is $3+6/10=3+3/5$, so

$$
2+\frac{8}{6+12/10}=2+\frac{4}{3+3/5}.
$$

Doing the same at every level gives the Biersach fraction in its simplest form:

$$
2+\frac{4}{3+\dfrac{3}{5+\dfrac{8}{7+\dfrac{15}{9+\cdots}}}}.
$$

Read the denominators downward: $3,5,7,9,\ldots$ follow the linear rule $2n+1$. The numerators below the first one, $3,8,15,\ldots$, are $1\cdot3,\ 2\cdot4,\ 3\cdot5,\ldots$, which follow the quadratic rule $n(n+2)$. We would like to change those rules and still get π.

**Isolate the part that matters.** Give a name to everything under the first numerator:

$$
\pi=2+4R,\qquad\text{where}\qquad
R=\frac{1}{3+\dfrac{3}{5+\dfrac{8}{7+\cdots}}}.
$$

Solve for $R$ by subtracting 2 and dividing by 4:

$$
R=\frac{\pi-2}{4}=\frac{\pi}{4}-\frac12\approx0.2854.
$$

So the Biersach fraction is really a fraction for the number $\pi/4-1/2$. The key idea of this note is that the same number is also an **area**. Once we see $R$ as an area, calculus gives us ways to change it that algebra alone does not suggest.

## 2. Find an area equal to the part we need

We want an integral equal to $R=\pi/4-1/2$. Build it one term at a time.

**The term $\pi/4$.** The simplest area equal to $\pi/4$ is a rectangle of height 1 and width $\pi/4$:

$$
\int_0^{\pi/4}1\,d\theta=\frac{\pi}{4}.
$$

**The term $1/2$.** Can we get $1/2$ from an integral over the same interval? The angle $\pi/4$ is 45 degrees. Doubling it gives $\pi/2$, where sine is exactly 1. That suggests trying $\cos(2\theta)$, whose antiderivative is $\tfrac12\sin(2\theta)$:

$$
\int_0^{\pi/4}\cos(2\theta)\,d\theta
=\frac{\sin(\pi/2)-\sin(0)}{2}=\frac12.
$$

**Subtract.** Both integrals run over the same interval, so we can subtract the integrands. The identity $\cos(2\theta)=1-2\sin^2\theta$ then shortens the result:

$$
R=\frac{\pi}{4}-\frac12
=\int_0^{\pi/4}\big(1-\cos(2\theta)\big)\,d\theta
=\int_0^{\pi/4}2\sin^2\theta\,d\theta.
$$

So $R$ is the area under the curve $2\sin^2\theta$ between 0 and $\pi/4$.

**Make a family.** One integral gave us one fraction. To find a *different* fraction for the same π, we need a different integral that still contains π. A natural experiment is to raise the function under the integral, called the **integrand**, to a power before integrating:

| Power we choose | Function under the integral |
| ---: | --- |
| 0 | $1$ |
| 1 | $2\sin^2\theta$ |
| 2 | $(2\sin^2\theta)^2=4\sin^4\theta$ |
| 3 | $(2\sin^2\theta)^3=8\sin^6\theta$ |

Call the power in the left column $m$ and the resulting area $I_m$. Here $\sin^4\theta$ means $(\sin\theta)^4$. Every row uses the same endpoints:

$$
I_m=\int_0^{\pi/4}(2\sin^2\theta)^m\,d\theta
=2^m\int_0^{\pi/4}\sin^{2m}\theta\,d\theta.
$$

We already know two members of the family: $I_0=\pi/4$ and $I_1=\pi/4-1/2=R$.

**Keep $m$ and $n$ apart.** The letter $m$ chooses the integral, and it is chosen once. The letter $n$ counts the levels of the continued fraction, and it keeps growing. Choosing $m=1$ keeps $2\sin^2\theta$ under the integral even if we evaluate the fraction to depth $n=24$.

**What we hope for.** Both known areas have the form (a fraction) × π − (a fraction). That form is what makes an area useful to us, because an equation like $I_1=\pi/4-1/2$ can be solved for π. If every $I_m$ has that form, every $I_m$ gives a formula for π. The next step checks.

## 3. Calculate the next area using the one we know

**The tool: integration by parts.** The product rule says $(uv)'=u'v+uv'$. Integrate both sides from $a$ to $b$. By the fundamental theorem, the left side becomes $uv$ evaluated at $b$ minus $uv$ evaluated at $a$, written $[uv]_a^b$. Moving one integral to the other side gives

$$
\int_a^b u\,v'\,d\theta=\big[uv\big]_a^b-\int_a^b u'\,v\,d\theta.
$$

This trades the integral of $uv'$ for the integral of $u'v$, which is worth doing whenever the second one is easier.

**A worked row: $m=2$.** We need the integral of $\sin^4\theta$. Split it as $\sin^3\theta\cdot\sin\theta$ and choose

$$
u=\sin^3\theta,\qquad v'=\sin\theta
\qquad\text{so that}\qquad
u'=3\sin^2\theta\cos\theta,\qquad v=-\cos\theta.
$$

Substituting into the formula, the two minus signs in the last integral make a plus:

$$
\int_0^{\pi/4}\sin^4\theta\,d\theta
=\left[-\sin^3\theta\cos\theta\right]_0^{\pi/4}
+3\int_0^{\pi/4}\sin^2\theta\cos^2\theta\,d\theta.
$$

Two simplifications finish the job.

- *The bracket.* At $\theta=0$ the sine is zero, so that end contributes nothing. At $\theta=\pi/4$ both sine and cosine equal $1/\sqrt2$, so the bracket is $-(1/\sqrt2)^4=-1/4$.
- *The remaining integral.* Replace $\cos^2\theta$ with $1-\sin^2\theta$. The integrand becomes $\sin^2\theta-\sin^4\theta$. The first piece is an integral we already know. The second piece is the very integral we are solving for, so we can move it to the left side.

To write this compactly, let $S_m$ stand for the plain sine integral, without the factor $2^m$:

$$
S_m=\int_0^{\pi/4}\sin^{2m}\theta\,d\theta,\qquad\text{so}\qquad I_m=2^mS_m.
$$

In this notation the equation above reads

$$
S_2=-\frac14+3(S_1-S_2),
\qquad\text{which rearranges to}\qquad
4S_2=-\frac14+3S_1.
$$

Since $I_2=4S_2$ and $S_1=I_1/2$, this says $I_2=\tfrac32I_1-\tfrac14$. Put in $I_1=\pi/4-1/2$:

$$
I_2=\frac32\left(\frac{\pi}{4}-\frac12\right)-\frac14=\frac{3\pi}{8}-1.
$$

The new area again has the form (a fraction) × π − (a fraction), as we hoped.

**The same calculation for any row.** Nothing above depended on the power being 4. For any $m\ge1$, split off one sine:

$$
S_m=\int_0^{\pi/4}\underbrace{\sin^{2m-1}\theta}_{u}\;
                 \underbrace{\sin\theta}_{v'}\,d\theta.
$$

Now $u'=(2m-1)\sin^{2m-2}\theta\cos\theta$ and $v=-\cos\theta$, and integration by parts gives

$$
S_m=\left[-\sin^{2m-1}\theta\cos\theta\right]_0^{\pi/4}
+(2m-1)\int_0^{\pi/4}\sin^{2m-2}\theta\cos^2\theta\,d\theta.
$$

The bracket is zero at $\theta=0$ and equals $-(1/\sqrt2)^{2m}=-2^{-m}$ at $\theta=\pi/4$. Replacing $\cos^2\theta$ with $1-\sin^2\theta$ turns the last integral into $S_{m-1}-S_m$. So

$$
S_m=-2^{-m}+(2m-1)(S_{m-1}-S_m).
$$

Collect the $S_m$ terms on the left:

$$
2m\,S_m=(2m-1)S_{m-1}-2^{-m}.
$$

Multiply through by $2^m$ to return to the $I$ areas. On the left, $2^mS_m=I_m$. On the right, $2^mS_{m-1}=2\cdot2^{m-1}S_{m-1}=2I_{m-1}$. Dividing by $2m$ then gives

$$
I_m=\frac{2m-1}{m}\,I_{m-1}-\frac{1}{2m}.
$$

This is a **recurrence**: a rule that calculates each row from the row before it. Starting from $I_0=\pi/4$ and applying it four times reaches the row the script uses.

| $m$ | Recurrence with the preceding row put in | Result |
| ---: | --- | --- |
| 0 | Area of the rectangle | $I_0=\pi/4$ |
| 1 | $(1/1)(\pi/4)-1/2$ | $I_1=\pi/4-1/2$ |
| 2 | $(3/2)(\pi/4-1/2)-1/4$ | $I_2=3\pi/8-1$ |
| 3 | $(5/3)(3\pi/8-1)-1/6$ | $I_3=5\pi/8-11/6$ |
| 4 | $(7/4)(5\pi/8-11/6)-1/8$ | $I_4=35\pi/32-10/3$ |

In the last row the coefficient of π is $(7/4)(5/8)=35/32$. The two constants combine to $-77/24-3/24=-80/24=-10/3$.

**Solve the last row for π.** Add $10/3$ to both sides and multiply by $32/35$:

$$
\pi=\frac{32}{35}\left(I_4+\frac{10}{3}\right)
=\frac{64}{21}+\frac{32}{35}I_4.
$$

**That gives the leading value $a_0=64/21$**, the first entry of the tuple. Compare the two formulas side by side:

$$
\text{Biersach }(m=1):\quad\pi=2+4\,I_1
\qquad\qquad
\text{New }(m=4):\quad\pi=\frac{64}{21}+\frac{32}{35}\,I_4.
$$

They have the same shape: a starting value plus a multiplier times an area. For Biersach we already have a continued fraction for the area $I_1$. It is the $R$ of step 1. What we still need is a continued fraction for $I_4$. Steps 4 to 6 build it.

## 4. Turn one area into a list of related areas

From here on **$m$ stays fixed at 4**. The area we need is

$$
I_4=\int_0^{\pi/4}(2\sin^2\theta)^4\,d\theta=\int_0^{\pi/4}16\sin^8\theta\,d\theta\approx0.1028.
$$

**Where we are heading.** Step 6 will show that a continued fraction appears whenever each entry of a list is tied to its two neighbors by a simple equation. Dividing that equation by the middle entry writes one ratio in terms of the next ratio, and that is exactly one level of a continued fraction. So the goal of steps 4 and 5 is to build such a list with $I_4$ as its first entry.

Powers of $x$ make a natural list: $1,x,x^2,x^3,\ldots$ Neighboring powers are related by one multiplication. To use them, we first rewrite the area in terms of a variable $x$ chosen so that the integrand becomes a polynomial raised to a power.

**Choose the new variable.** Start from $\sin^2\theta=1-\cos^2\theta$, so that

$$
2\sin^2\theta=2-2\cos^2\theta=2-\big(\sqrt2\cos\theta\big)^2.
$$

The quantity $\sqrt2\cos\theta$ equals 1 at $\theta=\pi/4$. Subtract 1 from it so that the new variable is zero at that endpoint:

$$
x=\sqrt2\cos\theta-1,\qquad\text{that is,}\qquad\sqrt2\cos\theta=x+1.
$$

Then the integrand we started from is a polynomial in $x$. Call it $Q(x)$:

$$
2\sin^2\theta=2-(x+1)^2=1-2x-x^2=Q(x).
$$

**Change the endpoints.** At $\theta=\pi/4$ we get $x=0$. At $\theta=0$ we get $x=\sqrt2-1\approx0.4142$. Call this number $r$. Two values of $Q$ will be used again and again:

$$
Q(0)=1,\qquad Q(r)=2-(r+1)^2=2-\big(\sqrt2\big)^2=0.
$$

**Change the differential.** Differentiating $x=\sqrt2\cos\theta-1$ gives $dx=-\sqrt2\sin\theta\,d\theta$. So one of the eight sine factors in $16\sin^8\theta$ must be set aside to become part of $dx$. Split the integrand accordingly:

$$
16\sin^8\theta
=\underbrace{2^{7/2}\sin^7\theta}_{(2\sin^2\theta)^{7/2}}\cdot\underbrace{\sqrt2\sin\theta}_{\text{goes into }dx}.
$$

Check the split by multiplying: $2^{7/2}\cdot2^{1/2}=2^4=16$ and $\sin^7\theta\cdot\sin\theta=\sin^8\theta$. The first factor is $Q(x)^{7/2}$, and the second, together with $d\theta$, is $-dx$. So

$$
16\sin^8\theta\,d\theta=-Q(x)^{7/2}\,dx.
$$

The exponent $7/2$ is nothing exotic. $Q^{7/2}$ means $\big(\sqrt Q\big)^7$, which makes sense because $Q$ stays between 0 and 1 on our interval. The power rule works for it just as it does for whole-number exponents.

**Assemble the new integral.** As $\theta$ runs from 0 up to $\pi/4$, $x$ runs from $r$ down to 0. Swapping the limits of an integral changes its sign, which cancels the minus sign above:

$$
I_4=\int_{r}^{0}-Q(x)^{7/2}\,dx=\int_0^r Q(x)^{7/2}\,dx.
$$

This is the same area as before, described in a new coordinate.

**Build the list.** Multiply the integrand by successive powers of $x$:

$$
J_n=\int_0^r x^n\,Q(x)^{7/2}\,dx,\qquad n=0,1,2,\ldots
$$

Here $n$ counts how many factors of $x$ we insert. At $n=0$ there are none, so **$J_0$ is the area $I_4$ we want**. At $n=1$ the extra factor is $x$, and at $n=2$ it is $x^2$. Moving from one $J$ to the next will turn out to add one level to the continued fraction, which is why this $n$ is the same $n$ as in step 1.

## 5. Find the equation that ties three neighbors together

We want an equation containing $J_0$, $J_1$, and $J_2$. The method is the fundamental theorem of calculus read backward:

1. Pick an expression that is zero at both endpoints, $x=0$ and $x=r$.
2. The integral of its derivative from 0 to $r$ is then $0-0=0$.
3. Work out the derivative. If it turns out to be a combination of the integrands of $J_0$, $J_1$, and $J_2$, then that same combination of $J$'s equals zero.

**Pick the expression.** All three integrands share the factor $Q^{7/2}$. Differentiating lowers an exponent by one, so differentiating $Q^{9/2}$ produces $Q^{7/2}$. Try the expression $x\,Q(x)^{9/2}$. It is zero at $x=0$ because of the factor $x$, and zero at $x=r$ because $Q(r)=0$.

**Differentiate it.** Use the product rule. The derivative of $x$ is 1, and the chain rule gives the derivative of $Q^{9/2}$ as $\tfrac92Q^{7/2}Q'$:

$$
\frac{d}{dx}\big(x\,Q^{9/2}\big)
=Q^{9/2}+x\cdot\frac92\,Q^{7/2}\,Q'
=Q^{7/2}\left(Q+\frac92\,xQ'\right).
$$

Since $Q=1-2x-x^2$ and $Q'=-2-2x$, the expression in parentheses is

$$
(1-2x-x^2)+\frac92x(-2-2x)=1-2x-x^2-9x-9x^2=1-11x-10x^2.
$$

**Integrate it.** The derivative is $(1-11x-10x^2)\,Q^{7/2}$. Integrate the three terms from 0 to $r$ one at a time. The term $1\cdot Q^{7/2}$ gives $J_0$. The term $-11x\cdot Q^{7/2}$ gives $-11J_1$. The term $-10x^2\cdot Q^{7/2}$ gives $-10J_2$. Their total is zero, so

$$
J_0=11J_1+10J_2.
$$

**The same calculation for any three neighbors.** Replace the $x$ in front by $x^n$, for a whole number $n\ge1$. The derivative of $x^n$ is $nx^{n-1}$, so the product rule now gives

$$
\frac{d}{dx}\big(x^n Q^{9/2}\big)
=\left[nx^{n-1}Q+\frac92\,x^n Q'\right]Q^{7/2}.
$$

Expand the two pieces inside the brackets separately:

$$
nx^{n-1}Q=nx^{n-1}-2nx^n-nx^{n+1},
\qquad
\frac92\,x^n Q'=-9x^n-9x^{n+1}.
$$

Adding them and collecting like powers, the bracket is $nx^{n-1}-(2n+9)x^n-(n+9)x^{n+1}$. The expression $x^nQ^{9/2}$ is again zero at both endpoints, so the integral of its derivative is zero. Integrating term by term, as before, gives the **three-neighbor equation**

$$
nJ_{n-1}=(2n+9)J_n+(n+9)J_{n+1}\qquad(n\ge1).
$$

Putting $n=1$ recovers $J_0=11J_1+10J_2$.

**A starting equation.** The three-neighbor equation only relates the $J$'s to each other. We need one more equation that pins down their actual size. Use $n=0$, where the expression is just $Q^{9/2}$. This time it is *not* zero at the left endpoint: it falls from $Q(0)^{9/2}=1$ to $Q(r)^{9/2}=0$, so the integral of its derivative is $0-1=-1$. Its derivative is $\tfrac92Q^{7/2}Q'=-9(1+x)Q^{7/2}$, whose integral is $-9J_0-9J_1$. Setting the two equal,

$$
-9J_0-9J_1=-1,\qquad\text{or}\qquad 9J_0+9J_1=1.
$$

A quick sanity check with numbers: $J_0=I_4\approx0.102784$, so this equation predicts $J_1\approx1/9-0.102784=0.008327$. Integrating $x\,Q^{7/2}$ numerically gives the same value.

## 6. Build the continued fraction by substitution

**First level.** Factor $J_0$ out of the starting equation. It reads $1=J_0\,(9+9J_1/J_0)$, so

$$
J_0=\frac{1}{9+9\,(J_1/J_0)}.
$$

The area we want is now written in terms of the ratio $J_1/J_0$.

**Second level.** Take the three-neighbor equation at $n=1$, divide it by $J_1$, and flip both sides:

$$
J_0=11J_1+10J_2
\quad\Longrightarrow\quad
\frac{J_0}{J_1}=11+10\,\frac{J_2}{J_1}
\quad\Longrightarrow\quad
\frac{J_1}{J_0}=\frac{1}{11+10\,(J_2/J_1)}.
$$

The ratio we needed is written in terms of the *next* ratio, $J_2/J_1$. This is the mechanism promised in step 4.

**Deeper levels.** The same two moves at $n=2$ and $n=3$ give

$$
\frac{J_2}{J_1}=\frac{2}{13+11\,(J_3/J_2)},\qquad
\frac{J_3}{J_2}=\frac{3}{15+12\,(J_4/J_3)}.
$$

**Substitute.** Put the second-level result into the formula for $J_0$:

$$
J_0=\frac{1}{9+\dfrac{9}{11+10\,(J_2/J_1)}}.
$$

Now replace $J_2/J_1$. Inside the denominator, $10\,(J_2/J_1)$ becomes $10\cdot2/(13+\cdots)$. That multiplication is where the numerator 20 comes from. One level further down, $11\cdot3=33$. Continuing forever,

$$
I_4=J_0=\frac{1}{9+\dfrac{9}{11+\dfrac{20}{13+\dfrac{33}{15+\cdots}}}}.
$$

**Read off the rules.** The denominators $9,11,13,15,\ldots$ follow the rule $2n+7$, starting at $n=1$. The numerators below the first one are $9,20,33,\ldots$, which are $1\cdot9,\ 2\cdot10,\ 3\cdot11,\ldots$ and follow the rule $n(n+8)$.

To confirm the numerator rule at *every* level, solve the three-neighbor equation for a general ratio, using the same two moves:

$$
\frac{J_n}{J_{n-1}}=\frac{n}{2n+9+(n+9)\,(J_{n+1}/J_n)}.
$$

In this line the multiplier of the next ratio is $n+9$. One level earlier, with $n-1$ in place of $n$, the multiplier is $(n-1)+9=n+8$. When this line is substituted into that one, the $n+8$ meets the $n$ on top and makes $n(n+8)$, just as $10\cdot2$ made 20.

**Return to π.** Step 3 gave $\pi=\dfrac{64}{21}+\dfrac{32}{35}I_4$. Insert the fraction for $I_4$:

$$
\pi=\frac{64}{21}
+\frac{32/35}{9+\dfrac{9}{11+\dfrac{20}{13+\dfrac{33}{15+\cdots}}}}.
$$

This is already a correct continued fraction for π. Only the awkward first numerator, $32/35$, keeps it from fitting the tuple. Step 7 deals with that.

**The connection to Biersach.** Nothing in steps 4 to 6 needed $m$ to be 4. For a general $m$ the sine power is $2m$, the substitution gives $Q^{m-1/2}$ in place of $Q^{7/2}$, and step 5 differentiates $x^nQ^{m+1/2}$. The number 9 in the worked example came from $2\cdot\tfrac92$, and in general it is $2\left(m+\tfrac12\right)=2m+1$. Using the numbering from step 1, the rules become

$$
a_n=2n+2m-1,\qquad b_n=n(n+2m)\qquad(n\ge1).
$$

Putting $m=4$ gives $2n+7$ and $n(n+8)$, as we just found. Putting $m=1$ gives $2n+1$ and $n(n+2)$, the simplified Biersach rules from step 1. The Biersach fraction is the $m=1$ member of this family, and the new fraction is the $m=4$ member.

## 7. Clear one fraction to get the seven Python entries

The first numerator is $32/35$, and we would like it to be a whole number. The scaling rule from step 1 does this: multiply the top and the whole bottom by 35. Look at what that does to the fraction at depth two:

$$
\frac{32/35}{9+\dfrac{9}{11}}
=\frac{32}{315+\dfrac{35\cdot9}{11}}
=\frac{32}{315+\dfrac{35^2\cdot9}{385}}.
$$

The first equality multiplies the top and bottom of the *outer* fraction by 35. That turns 9 into 315, but it leaves 11 untouched. The second equality applies the scaling rule again, to the *inner* fraction, so that 11 becomes 385 as well.

That is why the first numerator picks up one factor of 35, while each numerator below it picks up two: one from the level above it and one from its own level. Repeating this at every level multiplies every denominator by 35 and every later numerator by $35^2=1225$, without changing the value at any depth.

Step 1 did the same thing in reverse. There the factor was 2: the first numerator went from 8 to 4, the denominators were halved, and the later numerators were divided by $2^2=4$.

Expand the two scaled rules so the coefficients can be read off:

$$
35^2\,n(n+8)=1225n^2+9800n,
\qquad
35\,(2n+7)=70n+245.
$$

The script wants the seven numbers $(a_0,b_0,A,B,C,D,E)$, where $b_n=An^2+Bn+C$ and $a_n=Dn+E$:

| Tuple position | Where it comes from | Value in Python |
| --- | --- | ---: |
| $a_0$ | The leading value from step 3, $(32/35)(10/3)$ | `fmpq(64, 21)` |
| $b_0$ | The first numerator after scaling, $35\cdot(32/35)$ | 32 |
| $A$ | Coefficient of $n^2$ in $1225n^2+9800n$ | 1225 |
| $B$ | Coefficient of $n$ in that expression, $1225\cdot8$ | 9800 |
| $C$ | Constant term in that expression | 0 |
| $D$ | Coefficient of $n$ in $70n+245$ | 70 |
| $E$ | Constant term in that expression, $35\cdot7$ | 245 |

Reading down the last column gives the tuple in the order the script expects:

```python
(fmpq(64, 21), 32, 1225, 9800, 0, 70, 245)
```

`fmpq(64, 21)` tells Python-FLINT to store the leading value as the exact rational number $64/21$, with no rounding. Notice what the tuple does *not* contain: no integrals and no digits of π. The calculus was needed only to find these seven numbers. Once they are known, the script generates every level from the two rules $70n+245$ and $1225n^2+9800n$.

## 8. Check two depths by hand against the program

**By hand.** The rules give $a_1=70+245=315$ and $a_2=140+245=385$. The numerator between those two denominators is $b_1=1225+9800=11025$.

| Depth | Nested fraction | Exact estimate | Decimal |
| ---: | --- | ---: | ---: |
| 0 | $64/21$ | $64/21$ | 3.0476190476 |
| 1 | $64/21+32/315$ | $992/315$ | 3.1492063492 |
| 2 | $64/21+32/(315+11025/385)$ | $424/135$ | 3.1407407407 |

The estimates land below π, then above, then below, closing in from both sides.

**The way the script does it.** Working out a nested fraction by hand starts at the bottom, so going one level deeper means starting over. The script uses the $h/k$ algorithm from the slides instead, which works from the top down and reuses its previous results:

$$
h_n=a_n\,h_{n-1}+b_{n-1}\,h_{n-2},\qquad
k_n=a_n\,k_{n-1}+b_{n-1}\,k_{n-2}.
$$

The estimate at depth $n$ is $h_n/k_n$. In `decode_cf`, the variable `denominator` holds $a_n$ and `numerator` holds $b_{n-1}$ when these two lines run. The starting values are $(h_{-1},k_{-1})=(1,0)$ and $(h_0,k_0)=(64/21,1)$. At depth one,

$$
h_1=315\cdot\frac{64}{21}+32\cdot1=992,\qquad k_1=315\cdot1+32\cdot0=315.
$$

At depth two,

$$
h_2=385\cdot992+11025\cdot\frac{64}{21}=415520,\qquad
k_2=385\cdot315+11025\cdot1=132300.
$$

Dividing gives $992/315$ and $415520/132300=424/135$, the same two estimates as in the table. The tuple generates the fraction we derived.

## 9. Why continuing the fraction really reaches π

Agreement at two depths shows that the tuple was built correctly. It does not show that the estimates keep closing in on π. A fraction could track π for a while and then settle on a slightly different number. The integrals let us rule that out.

**Name what a cutoff leaves out.** From step 6, the exact value is $J_0=1/(9+9J_1/J_0)$. The depth-one estimate keeps the 9 and throws away $9J_1/J_0$. Call that discarded piece $T_1$. The depth-two estimate keeps $9+9/11$, and what it throws away sits one level further down: $T_2=10J_2/J_1$. In general, define the **tail**

$$
T_n=(n+8)\,\frac{J_n}{J_{n-1}}.
$$

Stopping at depth $n$ means replacing $T_n$ by zero. The ratio formula from step 6 connects each tail to the next one:

$$
T_n=\frac{n(n+8)}{2n+9+T_{n+1}}.
$$

Two facts control how much a cutoff can matter.

**Fact 1: a tail is never large.** The integrand of $J_n$ is the integrand of $J_{n-1}$ times one more factor of $x$. On our interval $x$ is never bigger than $r\approx0.4142$, so that extra factor can only shrink the area: $0<J_n\le r\,J_{n-1}$. Therefore $T_n\le(n+8)\,r$.

**Fact 2: each level shrinks a mistake to less than a quarter of its size.** Suppose we use a wrong value $u$ for $T_{n+1}$ where the right value is $v$, both of them zero or positive. How wrong is the resulting $T_n$? Subtract the two fractions over a common denominator. The size of the difference is

$$
\frac{n(n+8)\,|u-v|}{(2n+9+u)(2n+9+v)}
\le\frac{n(n+8)}{(2n+9)^2}\,|u-v|
<\frac14\,|u-v|.
$$

The first inequality holds because dropping $u$ and $v$ from the bottom can only make the fraction larger. The second says $4n(n+8)<(2n+9)^2$, which is true because the right side minus the left side is $4n+81$, a positive number.

**Put the two facts together.** Stop at depth $N$. That replaces $T_N$ by zero, a mistake of size at most $(N+8)\,r$ by Fact 1. The mistake then travels up through $N-1$ levels to reach $T_1$, and by Fact 2 each level cuts it to less than a quarter. So the mistake in $T_1$ is at most

$$
\frac{(N+8)\,r}{4^{\,N-1}}.
$$

As $N$ grows, the top grows by a fixed amount each time while the bottom is multiplied by 4 each time, so this goes to zero. The last two operations, $J_0=1/(9+T_1)$ and $\pi=64/21+(32/35)J_0$, turn a small mistake in $T_1$ into an even smaller mistake in the estimate of π. So the estimates approach exactly the π that appeared in the integral of step 2, and nothing else.

This bound is deliberately generous. Its job is to prove that the error goes to zero, not to predict its size. At depth 21 it guarantees an error in π below about $1.2\times10^{-13}$, while the true error there is $5.9\times10^{-19}$.

## 10. How much accuracy does the choice of integral buy?

We now know what the fraction approaches. Return to the opening question: how many steps does it take to get there? The **absolute error** at a given depth is the distance between that estimate and π. These are the results the script prints for the two members of the family:

| Fraction | First depth with absolute error below $10^{-18}$ | Absolute error at depth 24 |
| --- | ---: | ---: |
| Biersach ($m=1$) | 24 | $3.86083\times10^{-19}$ |
| Integral-based ($m=4$) | 21 | $2.82711\times10^{-21}$ |

So $m=4$ reaches the target three steps earlier. If both fractions run for 24 steps, its error is about 137 times smaller.

**Where the gain comes from.** It does not come from the factor 35 in step 7. That scaling leaves every estimate unchanged. The gain comes from choosing a different integral, and part of it is visible before the fraction even starts. The leading value alone is $a_0=2$ for $m=1$, but $a_0=64/21\approx3.048$ for $m=4$. The new fraction starts much closer to π.

**A head start, not a faster pace.** Divide each error by the error one step before it. For both fractions that ratio settles near 0.17, which is the figure on the slide "How fast do the GCFs approach π?": each step eventually leaves about 17% of the previous error. The measured ratio creeps toward $r^2=(\sqrt2-1)^2\approx0.1716$, where $r$ is the same endpoint that appeared in step 4. So changing $m$ does not make each step more effective. It moves the whole error curve down by a constant factor, which is why the two curves in the script's plot run nearly parallel.

**Why choose 4 in particular?** Nothing singles it out. Every member of the family is a valid fraction for π, and each larger $m$ starts closer and finishes sooner:

| $m$ | Leading value $a_0$ | Absolute error at depth 20 | First depth below $10^{-18}$ |
| ---: | --- | ---: | ---: |
| 1 | $2$ | $4.47\times10^{-16}$ | 24 |
| 2 | $8/3\approx2.667$ | $8.42\times10^{-17}$ | 23 |
| 3 | $44/15\approx2.933$ | $1.67\times10^{-17}$ | 22 |
| 4 | $64/21\approx3.048$ | $3.48\times10^{-18}$ | 21 |
| 9 | $2404096/765765\approx3.139$ | $2.36\times10^{-21}$ | 17 |

The price of a larger $m$ is a clumsier tuple. For $m=9$ the multiplier is $512/12155$, so the factor to clear in step 7 is 12155 instead of 35, and the numerator rule carries $12155^2$, about 148 million. The choice $m=4$ beats Biersach by three steps while every entry of its tuple still has at most four digits.

**The whole derivation in one breath.** Once the single choice $m=4$ is made, nothing else is free. The recurrence of step 3 fixes the leading value $64/21$ and the multiplier $32/35$. The three-neighbor equation of step 5 fixes the rules $2n+7$ and $n(n+8)$. Clearing the 35 in step 7 turns those into the seven entries of the tuple.
