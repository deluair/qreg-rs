# Mathematical Specification: `qreg-rs`

**Quantile Regression, Quantile Process Inference, and Counterfactual Distribution Decomposition in Pure Base Rust**

---

## 1. Scope, Notation, and Conventions

This document provides the complete mathematical and algorithmic specification for `qreg-rs`. Every estimator, linear program, numerical linear algebra factorization, asymptotic covariance matrix, bootstrap scheme, and counterfactual functional implemented in `qreg-core` adheres strictly to the equations and finite-sample conventions defined below.

### 1.1 General Notation

| Symbol | Dimension / Domain | Meaning |
|---|---|---|
| $n$ | $\mathbb{N}$ ($n > p$) | Number of observations |
| $p$ | $\mathbb{N}$ ($p \ge 1$) | Number of regressors (columns of $X$, typically including an intercept) |
| $y$ | $\mathbb{R}^n$ | Response vector $(y_1, \dots, y_n)^T$ |
| $X$ | $\mathbb{R}^{n \times p}$ | Design matrix with $i$-th row $x_i^T \in \mathbb{R}^{1 \times p}$ |
| $\omega$ | $\mathbb{R}_{>0}^n$ | Optional strictly positive observation weights (default $\omega = \mathbf{1}_n$) |
| $\tau$ | $(0, 1)$ | Target quantile index |
| $\mathcal{T}$ | $\{\tau_1, \dots, \tau_K\} \subset (0, 1)$ | Strictly increasing quantile grid (default $\{0.05, 0.10, \dots, 0.95\}$, $K = 19$) |
| $\beta(\tau)$ | $\mathbb{R}^p$ | Conditional $\tau$-th quantile parameter vector |
| $u_i(\tau)$ | $\mathbb{R}$ | Residual $y_i - x_i^T \beta(\tau)$ |
| $G$ | $\mathbb{N}$ ($G \ge 2$) | Number of disjoint clusters $\mathcal{C}_1, \dots, \mathcal{C}_G$ partitioning $\{1, \dots, n\}$ |
| $B$ | $\mathbb{N}$ | Number of bootstrap replications |
| $\Phi(\cdot), \phi(\cdot)$ | $\mathbb{R} \to (0, 1), \mathbb{R}_{>0}$ | Standard normal CDF and PDF |
| $\mathbf{1}\{\cdot\}$ | $\{0, 1\}$ | Indicator function |
| $\odot$ | $\mathbb{R}^n \times \mathbb{R}^n \to \mathbb{R}^n$ | Elementwise (Hadamard) product |

Throughout, all floating-point computations use IEEE-754 binary64 (`f64`, machine epsilon $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$).

---

## 2. Koenker–Bassett (1978) Quantile Regression

### 2.1 Conditional Quantile Model and Check-Loss Objective

Given covariates $X \in \mathbb{R}^{n \times p}$ and outcomes $y \in \mathbb{R}^n$, the linear conditional quantile model specifies

$$
Q_{Y \mid X}(\tau \mid x_i) = \inf \{ q \in \mathbb{R} : F_{Y \mid X}(q \mid x_i) \ge \tau \} = x_i^T \beta(\tau), \qquad \tau \in (0, 1).
$$

The Koenker & Bassett (1978) asymmetric piecewise-linear check loss is

$$
\rho_\tau(u) = u \big(\tau - \mathbf{1}\{u < 0\}\big) =
\begin{cases}
\tau u, & u \ge 0, \\
(\tau - 1) u, & u < 0.
\end{cases}
$$

Its subdifferential is $\partial \rho_\tau(u) = \{\tau\}$ for $u > 0$, $\{\tau - 1\}$ for $u < 0$, and $[\tau - 1, \tau]$ for $u = 0$. The canonical score function is

$$
\psi_\tau(u) = \tau - \mathbf{1}\{u < 0\} \in \{\tau - 1, \tau\}.
$$

For strictly positive weights $\omega_i > 0$ (with $\omega_i = 1$ in the unweighted case), the quantile regression estimator solves

$$
\hat{\beta}(\tau) \in \arg\min_{\beta \in \mathbb{R}^p} \hat{V}(\beta; \tau), \qquad
\hat{V}(\beta; \tau) = \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \beta).
$$

By positive homogeneity of $\rho_\tau$, $\omega_i \rho_\tau(y_i - x_i^T \beta) = \rho_\tau(\omega_i y_i - (\omega_i x_i)^T \beta)$ for all $\omega_i > 0$. Setting $\tilde{y}_i = \omega_i y_i$ and $\tilde{x}_i = \omega_i x_i$ reduces weighted quantile regression identically to the unweighted problem. All equations below therefore assume weights have been absorbed into $(y, X)$, while keeping track of the unscaled residuals $\hat{u}_i(\tau) = y_i - x_i^T \hat{\beta}(\tau)$ for inference.

### 2.2 Goodness of Fit: Pseudo-$R^1(\tau)$

Following Koenker & Machado (1999), the local goodness-of-fit statistic at quantile $\tau$ is

$$
R^1(\tau) = 1 - \frac{\hat{V}(\tau)}{\tilde{V}(\tau)},
$$

where $\hat{V}(\tau) = \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \hat{\beta}(\tau))$ is the fitted check loss and

$$
\tilde{V}(\tau) = \min_{\alpha \in \mathbb{R}} \sum_{i=1}^n \omega_i \rho_\tau(y_i - \alpha) = \sum_{i=1}^n \omega_i \rho_\tau\!\big(y_i - \hat{F}_{y,\omega}^{-1}(\tau)\big)
$$

is the restricted (intercept-only) check loss evaluated at the weighted empirical $\tau$-quantile of $y$. Whenever the model contains an intercept, $0 \le R^1(\tau) \le 1$. Edge case: if $\tilde{V}(\tau) \le 0$ (degenerate constant $y$), set $R^1(\tau) = 0$.

---

## 3. Frisch–Newton Interior-Point Algorithm with Mehrotra Predictor-Corrector (Portnoy & Koenker 1997)

### 3.1 Generalized Primal and Bounded-Variable Dual Linear Programs

To unify standard quantile regression ($\gamma = 0$) and the Hagemann (2017) wild cluster gradient bootstrap ($\gamma \neq 0$, Section 5.4), we solve the linearly perturbed quantile regression LP:

**Primal LP:**

$$
\min_{\beta \in \mathbb{R}^p,\; w \in \mathbb{R}_{\ge 0}^n,\; z \in \mathbb{R}_{\ge 0}^n}
\; \tau \mathbf{1}_n^T w + (1 - \tau)\mathbf{1}_n^T z - \gamma^T \beta
\qquad \text{subject to} \quad X\beta + w - z = y,\; w \ge 0,\; z \ge 0.
$$

Here $w_i = (y_i - x_i^T \beta)_+$ and $z_i = (x_i^T \beta - y_i)_+$ represent the positive and negative parts of the residual $u_i = w_i - z_i$.

Introducing dual multipliers $a \in \mathbb{R}^n$ for the equality constraint $X\beta + w - z = y$, the Lagrangian is

$$
\mathcal{L}_P(\beta, w, z, a)
= a^T y - (\gamma + X^T a)^T \beta + (\tau \mathbf{1}_n - a)^T w + \big((1 - \tau)\mathbf{1}_n + a\big)^T z,
$$

yielding the dual problem $\max_a y^T a$ subject to $X^T a = -\gamma$ and $-(1-\tau)\mathbf{1}_n \le a \le \tau \mathbf{1}_n$.

Shifting variables to $d = a + (1-\tau)\mathbf{1}_n \in [0, 1]^n$ and introducing upper-bound slacks $s = \mathbf{1}_n - d \in [0, 1]^n$, maximization of $y^T d$ converts to the standard bounded-variable minimization form of Portnoy & Koenker (1997, Section 3):

**Bounded-Variable Dual LP:**

$$
\min_{d, s \in \mathbb{R}^n} \; (-y)^T d
\qquad \text{subject to} \quad
X^T d = b, \quad d + s = \mathbf{1}_n, \quad d \ge 0, \quad s \ge 0,
$$

where the dual equality right-hand side is

$$
b = (1 - \tau) X^T \mathbf{1}_n - \gamma \in \mathbb{R}^p.
$$

The primal-dual optimality (KKT) conditions with barrier parameter $\mu > 0$ along the logarithmic central path are:

$$
\begin{aligned}
X^T d &= b && \text{(dual equality feasibility, } p \text{ equations)}, \\
d + s &= \mathbf{1}_n && \text{(upper-bound slack feasibility, } n \text{ equations)}, \\
X\beta + w - z &= y && \text{(primal residual feasibility, } n \text{ equations)}, \\
D Z \mathbf{1}_n &= \mu \mathbf{1}_n, \quad S W \mathbf{1}_n = \mu \mathbf{1}_n && \text{(perturbed complementarity, } 2n \text{ equations)}, \\
d, s, w, z &> 0,
\end{aligned}
$$

where $D = \operatorname{diag}(d)$, $S = \operatorname{diag}(s)$, $Z = \operatorname{diag}(z)$, $W = \operatorname{diag}(w)$.

**Exact Duality Gap Identity.** For any feasible primal-dual pair $(d, s, \beta, w, z)$,

$$
\text{Gap}(d, s, w, z)
= \Big[\tau \mathbf{1}_n^T w + (1-\tau)\mathbf{1}_n^T z - \gamma^T \beta\Big] - y^T\big(d - (1-\tau)\mathbf{1}_n\big)
= d^T z + s^T w \ge 0,
$$

with average complementarity measure

$$
\mu = \frac{d^T z + s^T w}{2n}.
$$

### 3.2 Column Equilibration (Preconditioning)

Empirical econometric panels such as Mincer wage regressions mix variables differing by orders of magnitude (e.g. binary indicators in $\{0, 1\}$, years of schooling in $[8, 20]$, and $\text{experience}^2$ up to $2000$). Before entering the interior-point loop, when `equilibrate_columns = true`, each column $j \in \{1, \dots, p\}$ of $X$ is scaled by

$$
c_j = \begin{cases}
\sqrt{\frac{1}{n} \sum_{i=1}^n X_{ij}^2}, & \text{if } \|X_{\cdot j}\|_2 > 10^{-12}\sqrt{n}, \\
1, & \text{otherwise},
\end{cases}
\qquad C = \operatorname{diag}(c_1, \dots, c_p).
$$

Define $X_{\text{eq}} = X C^{-1}$ and $\gamma_{\text{eq}} = C^{-1} \gamma$, so $b_{\text{eq}} = (1 - \tau) X_{\text{eq}}^T \mathbf{1}_n - \gamma_{\text{eq}} = C^{-1} b$. Since $X_{\text{eq}} \beta_{\text{eq}} = X \beta$ and $\gamma_{\text{eq}}^T \beta_{\text{eq}} = \gamma^T \beta$, the primal objective is invariant and the original parameter vector is recovered exactly via $\hat{\beta} = C^{-1} \hat{\beta}_{\text{eq}}$.

### 3.3 Linearized Newton System and Normal Equations

At iterate $(d, s, \beta, w, z)$ with $d, s, w, z > 0$, define the residual vectors

$$
r_b = b - X^T d \in \mathbb{R}^p, \qquad
r_u = \mathbf{1}_n - d - s \in \mathbb{R}^n, \qquad
r_c = y - X\beta - w + z \in \mathbb{R}^n,
$$

together with complementarity right-hand sides $r_{dz}, r_{sw} \in \mathbb{R}^n$. Retaining $(r_b, r_u, r_c)$ explicitly handles both infeasible starts ($\gamma \neq 0$) and floating-point drift along feasible trajectories.

The linearized KKT system for step $(\Delta d, \Delta s, \Delta \beta, \Delta w, \Delta z)$ is:

$$
\begin{aligned}
X^T \Delta d &= r_b, \\
\Delta d + \Delta s &= r_u, \\
X \Delta \beta + \Delta w - \Delta z &= r_c, \\
Z \Delta d + D \Delta z &= r_{dz}, \\
W \Delta s + S \Delta w &= r_{sw}.
\end{aligned}
$$

Eliminating $\Delta s = r_u - \Delta d$, $\Delta z = D^{-1}(r_{dz} - Z \Delta d)$, and $\Delta w = S^{-1}(r_{sw} - W r_u + W \Delta d)$ yields

$$
\big(D^{-1} Z + S^{-1} W\big) \Delta d = r_c + D^{-1} r_{dz} - S^{-1}(r_{sw} - W r_u) - X \Delta \beta.
$$

Define the positive diagonal scaling matrix $Q = \operatorname{diag}(q_1, \dots, q_n)$ with overflow-safe entries

$$
q_i = \left(\frac{z_i}{d_i} + \frac{w_i}{s_i}\right)^{-1}
= \frac{1}{\max(z_i/d_i, w_i/s_i)} \cdot \frac{1}{1 + \frac{\min(z_i/d_i, w_i/s_i)}{\max(z_i/d_i, w_i/s_i)}} > 0.
$$

To prevent extreme conditioning as observations approach the LP boundary, $q_i$ is clamped below at $0$ and guarded against overflow when forming $X^T Q X$ (Section 7.2).

Left-multiplying $\Delta d$ by $X^T$ and enforcing $X^T \Delta d = r_b$ yields the $p \times p$ symmetric positive definite **Frisch–Newton normal equations**:

$$
M \, \Delta \beta = \text{rhs}, \qquad
M = X^T Q X \in \mathbb{R}^{p \times p},
$$

$$
\text{rhs} = X^T Q \Big( r_c + D^{-1} r_{dz} - S^{-1}(r_{sw} - W r_u) \Big) - r_b \in \mathbb{R}^p.
$$

Once $\Delta \beta$ is obtained from the factored matrix $M$, the remaining step components follow in $O(np)$ operations via back-substitution:

$$
\begin{aligned}
\Delta d &= Q \Big( r_c + D^{-1} r_{dz} - S^{-1}(r_{sw} - W r_u) - X \Delta \beta \Big), \\
\Delta s &= r_u - \Delta d, \\
\Delta z &= D^{-1}\big(r_{dz} - Z \Delta d\big), \\
\Delta w &= S^{-1}\big(r_{sw} - W \Delta s\big).
\end{aligned}
$$

**Sanity check (affine feasible step).** When $r_b = 0$, $r_u = 0$, $r_c = 0$, $r_{dz} = -d \odot z$, and $r_{sw} = -s \odot w$, we have $D^{-1}r_{dz} - S^{-1}r_{sw} = w - z = y - X\beta$, so $(X^T Q X)(\beta + \Delta\beta_{\text{aff}}) = X^T Q y$ (weighted least squares with interior-point weights $Q$).

### 3.4 Mehrotra Predictor-Corrector Step

Each interior-point iteration constructs and factors $M = X^T Q X$ **once** ($O(np^2 + p^3)$) and solves two triangular systems ($O(p^2)$ each):

1. **Affine-scaling predictor step:** Set $r_{dz}^{\text{aff}} = -d \odot z$ and $r_{sw}^{\text{aff}} = -s \odot w$, solve $M \Delta\beta_{\text{aff}} = \text{rhs}^{\text{aff}}$, and back-substitute for $(\Delta d_{\text{aff}}, \Delta s_{\text{aff}}, \Delta z_{\text{aff}}, \Delta w_{\text{aff}})$.
2. **Maximum affine step lengths to the boundary:**
   $$
   \alpha_P^{\text{aff}} = \min\!\left(1,\; \min_{i:\,\Delta d_{\text{aff},i} < 0} \frac{-d_i}{\Delta d_{\text{aff},i}},\; \min_{i:\,\Delta s_{\text{aff},i} < 0} \frac{-s_i}{\Delta s_{\text{aff},i}}\right),
   $$
   $$
   \alpha_D^{\text{aff}} = \min\!\left(1,\; \min_{i:\,\Delta z_{\text{aff},i} < 0} \frac{-z_i}{\Delta z_{\text{aff},i}},\; \min_{i:\,\Delta w_{\text{aff},i} < 0} \frac{-w_i}{\Delta w_{\text{aff},i}}\right).
   $$
3. **Affine duality gap and centering parameter:**
   $$
   \mu_{\text{aff}} = \frac{(d + \alpha_P^{\text{aff}} \Delta d_{\text{aff}})^T (z + \alpha_D^{\text{aff}} \Delta z_{\text{aff}}) + (s + \alpha_P^{\text{aff}} \Delta s_{\text{aff}})^T (w + \alpha_D^{\text{aff}} \Delta w_{\text{aff}})}{2n},
   $$
   $$
   \sigma = \operatorname{clamp}\!\left(\left(\frac{\mu_{\text{aff}}}{\mu}\right)^3,\; 0,\; 1\right).
   $$
   If $\alpha_P^{\text{aff}} = 1$, $\alpha_D^{\text{aff}} = 1$, and $\mu_{\text{aff}}$ already satisfies the duality gap tolerance, accept the affine step directly.
4. **Combined predictor-corrector step:** Reusing the factorization of $M$, set
   $$
   r_{dz}^{\text{cc}} = \sigma \mu \mathbf{1}_n - d \odot z - \Delta d_{\text{aff}} \odot \Delta z_{\text{aff}},
   $$
   $$
   r_{sw}^{\text{cc}} = \sigma \mu \mathbf{1}_n - s \odot w - \Delta s_{\text{aff}} \odot \Delta w_{\text{aff}},
   $$
   solve $M \Delta\beta = \text{rhs}^{\text{cc}}$, and back-substitute for $(\Delta d, \Delta s, \Delta z, \Delta w)$.
5. **Fraction-to-the-boundary step lengths** ($\beta_{\text{damp}} = 0.99995$, matching Portnoy & Koenker 1997):
   $$
   \alpha_P = \min\!\left(1,\; \beta_{\text{damp}} \min\!\left(\min_{i:\,\Delta d_i < 0} \frac{-d_i}{\Delta d_i},\; \min_{i:\,\Delta s_i < 0} \frac{-s_i}{\Delta s_i}\right)\right),
   $$
   $$
   \alpha_D = \min\!\left(1,\; \beta_{\text{damp}} \min\!\left(\min_{i:\,\Delta z_i < 0} \frac{-z_i}{\Delta z_i},\; \min_{i:\,\Delta w_i < 0} \frac{-w_i}{\Delta w_i}\right)\right).
   $$
6. **Iterate update:**
   $$
   (d, s) \leftarrow (d, s) + \alpha_P (\Delta d, \Delta s), \qquad
   (\beta, w, z) \leftarrow (\beta, w, z) + \alpha_D (\Delta \beta, \Delta w, \Delta z).
   $$

### 3.5 Initialization and Stopping Criteria

**Initialization:**
1. Set $d^{(0)} = (1 - \tau)\mathbf{1}_n$ and $s^{(0)} = \tau \mathbf{1}_n$. Then $r_u^{(0)} = 0$ identically, and $r_b^{(0)} = 0$ whenever $\gamma = 0$.
2. Compute $\beta^{(0)}$ via Householder QR least squares minimizing $\|y - X\beta\|_2$, and let $r^{(0)} = y - X\beta^{(0)}$.
3. Set scale floor $\delta_0 = \max\!\left(10^{-2},\; 0.1 \cdot \|r^{(0)}\|_2 / \sqrt{n}\right)$, and initialize
   $$
   w_i^{(0)} = \max(r_i^{(0)}, 0) + \delta_0 > 0, \qquad
   z_i^{(0)} = \max(-r_i^{(0)}, 0) + \delta_0 > 0.
   $$
   Note that $w_i^{(0)} - z_i^{(0)} = r_i^{(0)} = y_i - x_i^T \beta^{(0)}$ holds identically, so $r_c^{(0)} = 0$.

**Convergence Criteria:** Terminate with success when all three relative metrics fall below $\varepsilon_{\text{tol}}$ (default $\varepsilon_{\text{tol}} = 10^{-10}$, guaranteeing $\le 10^{-8}$ coefficient accuracy and safely exceeding the $10^{-6}$ parity target):

$$
\frac{d^T z + s^T w}{1 + |\text{Obj}_P| + |\text{Obj}_D|} < \varepsilon_{\text{tol}}, \qquad
\frac{\|r_c\|_2}{1 + \|y\|_2} < \varepsilon_{\text{tol}}, \qquad
\frac{\|r_b\|_2}{1 + \|b\|_2} < \varepsilon_{\text{tol}}.
$$

**Infeasibility / Unboundedness Guard (for $\gamma \neq 0$):** If $\|r_b\|_2$ fails to decrease while $\mu$ stalls or $\|\beta\|_2$ diverges past $10^{12} \max(1, \|y\|_2)$ with $d_i, s_i \to 0$, report `QregError::InfeasibleProblem`.

### 3.6 Exact Preprocessing / Globbing for Large $n$ (Portnoy & Koenker 1997, Section 4)

For large samples ($n \ge n_{\text{preproc}}$, default $n_{\text{preproc}} = 4{,}000$, and $\gamma = 0$), Portnoy & Koenker (1997) accelerate Frisch–Newton to near-linear time $O(np + n^{2/3} p^{7/3} + p^3)$ while preserving the **exact global optimum**:

1. **Pilot Subsample:** Draw a deterministic random subset $S_0 \subset \{1, \dots, n\}$ without replacement of size $m = \min\!\left(\lfloor n/2 \rfloor,\; \max\!\left(5p,\; \lceil \theta (p n)^{2/3} \rceil\right)\right)$ (default $\theta = 0.8$). Solve Frisch–Newton on $S_0$ to obtain pilot estimate $\tilde{\beta}$ and pilot inverse Gram matrix $G_0 = (X_{S_0}^T X_{S_0})^{-1}$.
2. **Confidence Band Partition:** For every $i = 1, \dots, n$, compute the leverage scale $\ell_i = \sqrt{x_i^T G_0 x_i}$ and pilot residual $\tilde{r}_i = y_i - x_i^T \tilde{\beta}$. Choose multiplier $M_c > 0$ so that the ambiguous middle band $J_M$ contains approximately $\min(n/2,\; \lceil 3 \sqrt{p n} \rceil)$ observations:
   $$
   J_L = \{ i : \tilde{r}_i < -M_c \ell_i \}, \qquad
   J_H = \{ i : \tilde{r}_i > +M_c \ell_i \}, \qquad
   J_M = \{ i : |\tilde{r}_i| \le M_c \ell_i \}.
   $$
3. **Exact Globbing Reduction:** Collapse all observations in $J_L$ into a single negative pseudo-observation ("glob") $(x_L, y_L)$ and all observations in $J_H$ into a single positive glob $(x_H, y_H)$:
   $$
   x_L = \sum_{i \in J_L} x_i, \quad y_L = x_L^T \tilde{\beta} - \Lambda, \qquad
   x_H = \sum_{i \in J_H} x_i, \quad y_H = x_H^T \tilde{\beta} + \Lambda,
   $$
   where $\Lambda = 10^4 \max\!\left(1,\; \max_i |y_i| + \|x_L\|_2 \|\tilde{\beta}\|_2 + \|x_H\|_2 \|\tilde{\beta}\|_2\right)$ ensures the two globs remain strictly on their assigned sides of the hyperplane. By linearity of the subgradient on open half-spaces, replacing $J_L$ by $(x_L, y_L)$ and $J_H$ by $(x_H, y_H)$ leaves the KKT conditions for all $i \in J_M$ unchanged provided the sign predictions on $J_L$ and $J_H$ hold at the optimum.
4. **Reduced Solve and Exact Optimality Verification (Fix-Up Loop):**
   - Solve Frisch–Newton on the reduced dataset $J_M \cup \{(x_L, y_L), (x_H, y_H)\}$ of size $|J_M| + 2$ to get $\hat{\beta}_{\text{glob}}$.
   - Verify every original observation $i \in J_L \cup J_H$ using $\hat{r}_i = y_i - x_i^T \hat{\beta}_{\text{glob}}$:
     $$
     V_L = \{ i \in J_L : \hat{r}_i \ge -10^{-12} \}, \qquad
     V_H = \{ i \in J_H : \hat{r}_i \le +10^{-12} \}.
     $$
   - If $V_L \cup V_H = \emptyset$ and the two globs maintain their intended residual signs, convexity guarantees that $\hat{\beta}_{\text{glob}}$ is an **exact global optimum** of the full $n$-observation LP.
   - Otherwise, move $V_L \cup V_H$ out of $(J_L, J_H)$ into $J_M$, update $(x_L, x_H)$ incrementally, and re-solve. If $|J_M| > 0.65 n$ or the fix-up loop exceeds 8 rounds, fall back automatically to a full-sample Frisch–Newton solve.

---

## 4. Full Quantile Process Across $\tau \in \mathcal{T}$

### 4.1 Multi-Core Estimation

Given a strictly increasing grid $\mathcal{T} = \{\tau_1 < \tau_2 < \dots < \tau_K\} \subset (0, 1)$ (canonical benchmark grid: $\tau_k = 0.05 k$ for $k = 1, \dots, 19$), the quantile process estimator produces the $K \times p$ coefficient matrix

$$
\hat{B}(\mathcal{T}) = \begin{bmatrix} \hat{\beta}(\tau_1)^T \\ \vdots \\ \hat{\beta}(\tau_K)^T \end{bmatrix} \in \mathbb{R}^{K \times p}.
$$

Each $\tau_k$ solves an independent LP over read-only $(y, X, \omega)$, parallelized across worker threads via `std::thread::scope` with zero heap duplication of $X$ and deterministic thread-indexed RNG streams (for preprocessing subsampling).

### 4.2 Quantile Crossing Diagnostics and Monotone Rearrangement

Because linear conditional quantile models are estimated separately at each $\tau_k$, finite-sample estimates may violate monotonicity $x_i^T \hat{\beta}(\tau_k) \le x_i^T \hat{\beta}(\tau_{k+1})$ at some covariate points $x_i$. `qreg-core` computes:

- `n_obs_with_crossing`: count of $i \in \{1, \dots, n\}$ for which $\exists k$ with $x_i^T \hat{\beta}(\tau_{k+1}) < x_i^T \hat{\beta}(\tau_k) - 10^{-12}$.
- `total_crossing_pairs`: $\sum_{i=1}^n \sum_{k=1}^{K-1} \mathbf{1}\{x_i^T \hat{\beta}(\tau_{k+1}) < x_i^T \hat{\beta}(\tau_k) - 10^{-12}\}$.
- `max_inversion_magnitude`: $\max_{i, k} \max\!\big(0,\; x_i^T \hat{\beta}(\tau_k) - x_i^T \hat{\beta}(\tau_{k+1})\big)$.

When monotone rearrangement is requested (Chernozhukov, Fernández-Val & Galichon 2010), for each observation $i$ the fitted conditional quantile curve $\{\hat{q}_{i,1}, \dots, \hat{q}_{i,K}\}$ is sorted in non-decreasing order $\hat{q}_{i,(1)} \le \dots \le \hat{q}_{i,(K)}$, which weakly reduces $L^p$ estimation error uniformly for all $p \in [1, \infty]$.

### 4.3 Interquantile Difference Inference

For any pair $\tau_1 < \tau_2$ in $\mathcal{T}$, the interquantile slope difference is $\hat{\delta}(\tau_2, \tau_1) = \hat{\beta}(\tau_2) - \hat{\beta}(\tau_1)$. Under joint asymptotic normality (Koenker 2005, Theorem 4.2), the joint asymptotic covariance between $\sqrt{n}(\hat{\beta}(\tau_1) - \beta(\tau_1))$ and $\sqrt{n}(\hat{\beta}(\tau_2) - \beta(\tau_2))$ is

$$
\operatorname{Cov}_{\text{asymp}}\!\big(\sqrt{n}\hat{\beta}(\tau_1), \sqrt{n}\hat{\beta}(\tau_2)\big)
= \big(\min(\tau_1, \tau_2) - \tau_1 \tau_2\big) H_n(\tau_1)^{-1} J_n H_n(\tau_2)^{-1}
$$

(for unclustered heteroskedastic errors) and, for clustered observations,

$$
\widehat{\operatorname{Cov}}_{\text{cluster}}\!\big(\hat{\beta}(\tau_1), \hat{\beta}(\tau_2)\big)
= c_{\text{dof}}^{\text{cluster}} \, A_n(\tau_1)^{-1} \left(\sum_{g=1}^G S_g(\tau_1) S_g(\tau_2)^T\right) A_n(\tau_2)^{-1},
$$

yielding $\widehat{\operatorname{Var}}(\hat{\delta}) = \widehat{\operatorname{Var}}(\hat{\beta}(\tau_2)) + \widehat{\operatorname{Var}}(\hat{\beta}(\tau_1)) - \widehat{\operatorname{Cov}}(\hat{\beta}(\tau_2), \hat{\beta}(\tau_1)) - \widehat{\operatorname{Cov}}(\hat{\beta}(\tau_1), \hat{\beta}(\tau_2))$. Equivalently, bootstrap covariance is obtained directly from the empirical covariance of $\hat{\beta}^{*(b)}(\tau_2) - \hat{\beta}^{*(b)}(\tau_1)$ using identical resampling weights across $\tau_1, \tau_2$.

---

## 5. Asymptotic and Bootstrap Inference

### 5.1 Powell (1991) Kernel Sandwich Covariance Estimator

Under standard regularity conditions (Koenker & Bassett 1978; Powell 1991), the quantile regression estimator satisfies the Bahadur representation

$$
\sqrt{n}\big(\hat{\beta}(\tau) - \beta(\tau)\big)
= H(\tau)^{-1} \frac{1}{\sqrt{n}} \sum_{i=1}^n x_i \psi_\tau(u_i(\tau)) + o_p(1),
$$

where the Hessian ("bread") matrix is

$$
H(\tau) = \mathbb{E}\!\big[f_{Y \mid X}\big(x_i^T \beta(\tau) \mid x_i\big) x_i x_i^T\big]
= \mathbb{E}\!\big[f_{u \mid X}(0 \mid x_i) x_i x_i^T\big].
$$

Powell (1991) estimates $H(\tau)$ directly without assuming i.i.d. errors by kernel smoothing around zero residuals:

$$
\hat{H}_n(\tau) = \frac{1}{n c_n} \sum_{i=1}^n \omega_i K\!\left(\frac{\hat{u}_i(\tau)}{c_n}\right) x_i x_i^T,
\qquad
\hat{A}_n(\tau) = n \hat{H}_n(\tau) = \frac{1}{c_n} \sum_{i=1}^n \omega_i K\!\left(\frac{\hat{u}_i(\tau)}{c_n}\right) x_i x_i^T.
$$

#### Supported Symmetric Kernels $K(z)$ ($\int K(z)\,dz = 1$)

| Kernel | Formula $K(z)$ | Support | Canonical Reference |
|---|---|---|---|
| **Uniform (Box)** | $\frac{1}{2}\mathbf{1}\{|z| \le 1\}$ | $[-1, 1]$ | Powell (1991, Eq. 2.6) |
| **Epanechnikov** | $\frac{3}{4}(1 - z^2)\mathbf{1}\{|z| \le 1\}$ | $[-1, 1]$ | `statsmodels` default |
| **Gaussian** | $\frac{1}{\sqrt{2\pi}} \exp(-z^2/2)$ | $(-\infty, \infty)$ | R `quantreg` `se="ker"` |
| **Triangular (Bartlett)** | $(1 - |z|)\mathbf{1}\{|z| \le 1\}$ | $[-1, 1]$ | Classic kernel smoothing |

#### Bandwidth Selection Rules

Let $\hat{s}$ be Silverman's (1986) robust residual dispersion estimator:

$$
\hat{s} = \min\!\left(\hat{\sigma}_{\hat{u}},\; \frac{Q_{0.75}(\hat{u}) - Q_{0.25}(\hat{u})}{1.3489795003921634}\right),
$$

where $\hat{\sigma}_{\hat{u}}$ is the sample standard deviation of $\hat{u}$ (falling back to $\hat{\sigma}_{\hat{u}}$ if $\text{IQR}(\hat{u}) = 0$, and $1.3489795003921634 = 2\Phi^{-1}(0.75)$).

1. **Hall–Sheather (1988) quantile-scale bandwidth** ($O(n^{-1/3})$, optimal for confidence intervals and hypothesis tests, default for `quantreg` `se="ker"`):
   $$
   h_{HS}(\tau, n, \alpha) = n^{-1/3} z_{1-\alpha/2}^{2/3}
   \left[\frac{1.5\, \phi\big(\Phi^{-1}(\tau)\big)^2}{2\Phi^{-1}(\tau)^2 + 1}\right]^{1/3},
   \qquad z_{1-\alpha/2} = \Phi^{-1}(1 - \alpha/2).
   $$
2. **Bofinger (1975) quantile-scale bandwidth** ($O(n^{-1/5})$, optimal for density estimation):
   $$
   h_B(\tau, n) = n^{-1/5}
   \left[\frac{4.5\, \phi\big(\Phi^{-1}(\tau)\big)^4}{\big(2\Phi^{-1}(\tau)^2 + 1\big)^2}\right]^{1/5}.
   $$
3. **Mapping to residual scale $c_n$** (Koenker 2005, §3.4.2):
   Clamp $h_n$ recursively via $h_n \leftarrow h_n / 2$ until $\tau - h_n > 0$ and $\tau + h_n < 1$ (and ensure $h_n \le 0.99 \min(\tau, 1-\tau)$). Then
   $$
   c_n = \hat{s} \cdot \Big(\Phi^{-1}(\tau + h_n) - \Phi^{-1}(\tau - h_n)\Big).
   $$
4. **Silverman rule-of-thumb** (direct residual scale):
   $$
   c_n^{\text{Silv}} = 1.06 \, \hat{s} \, n^{-1/5} \quad (\text{Gaussian}), \qquad
   c_n^{\text{Powell-Box}} = \kappa_K \, \hat{s} \, n^{-1/5},
   $$
   with canonical variance-equivalent factor $\kappa_{\text{Unif}} = \sqrt{3} \cdot 1.06 \approx 1.836$, $\kappa_{\text{Epan}} = \sqrt{5} \cdot 1.06 \approx 2.370$, $\kappa_{\text{Tri}} = \sqrt{6} \cdot 1.06 \approx 2.596$ when `Silverman` is explicitly selected, or exact user-supplied $c_n > 0$ via `BandwidthRule::Manual(c_n)`.

#### Heteroskedastic and Cluster-Robust Sandwich Variance Matrices

- **Unclustered Heteroskedastic Powell (1991) Sandwich:**
  $$
  \widehat{\operatorname{Var}}_{\text{Powell}}(\hat{\beta}(\tau))
  = c_{\text{dof}}^{\text{hc}} \, \tau(1 - \tau)\, \hat{A}_n(\tau)^{-1} \left(\sum_{i=1}^n \omega_i^2 x_i x_i^T\right) \hat{A}_n(\tau)^{-1},
  $$
  where $c_{\text{dof}}^{\text{hc}} = \frac{n}{n - p}$ if `small_sample_dof = true` and $1$ if `false` (note: setting `small_sample_dof = false`, `KernelType::Gaussian`, `BandwidthRule::HallSheather` matches R `quantreg::summary.rq(..., se = "ker")` directly).
- **Cluster-Robust Powell Sandwich (Parente & Santos Silva 2016):**
  For disjoint clusters $\mathcal{C}_1, \dots, \mathcal{C}_G$ ($G \ge 2$), define the cluster score vector $S_g(\tau) = \sum_{i \in \mathcal{C}_g} \omega_i a_i(\tau) x_i \in \mathbb{R}^p$, where $a_i(\tau) = d_i(\tau) - (1 - \tau) \in [\tau - 1, \tau] = \partial \rho_\tau(\hat{u}_i(\tau))$ is the exact KKT optimal dual subgradient (which equals $\psi_\tau(\hat{u}_i) = \tau - \mathbf{1}\{\hat{u}_i < 0\}$ everywhere off the $p$-observation LP basis and satisfies $\sum_{g=1}^G S_g(\tau) = 0$ identically, eliminating 1-ULP sign-flip discontinuities at basic zero residuals; falls back to $\psi_\tau(\hat{u}_i)$ if no dual vector is supplied), and clustered meat matrix $\hat{\Omega}_G(\tau) = \sum_{g=1}^G S_g(\tau) S_g(\tau)^T$. Then
  $$
  \widehat{\operatorname{Var}}_{\text{Powell-Cluster}}(\hat{\beta}(\tau))
  = c_{\text{dof}}^{\text{cluster}} \, \hat{A}_n(\tau)^{-1} \hat{\Omega}_G(\tau) \hat{A}_n(\tau)^{-1},
  $$
  with exact small-sample cluster degrees-of-freedom correction
  $$
  c_{\text{dof}}^{\text{cluster}} =
  \begin{cases}
  \dfrac{G}{G - 1} \cdot \dfrac{n - 1}{n - p}, & \text{if } \texttt{small\_sample\_dof = true}, \\[8pt]
  1, & \text{if } \texttt{small\_sample\_dof = false}.
  \end{cases}
  $$

**Finite-Sample Note on Exact Zero Residuals:** At a non-degenerate LP vertex, exactly $p$ observations satisfy $\hat{u}_i(\tau) = 0$ and receive weight $K(0)/c_n$ in $\hat{A}_n(\tau)$, which is $O(p/(n c_n)) = o(1)$ asymptotically and matches both Powell (1991) Eq. (2.6) and R `quantreg`.

### 5.2 Paired (XY) Bootstrap and Paired Cluster Bootstrap

#### Independent Paired (XY) Bootstrap
For each replication $b = 1, \dots, B$:
1. Draw $n$ indices $(i_1^{(b)}, \dots, i_n^{(b)})$ independently and uniformly with replacement from $\{1, \dots, n\}$ (equivalently, multinomial observation multiplicities $m_i^{(b)} \sim \operatorname{Multinomial}(n; 1/n, \dots, 1/n)$).
2. Solve the weighted Frisch–Newton LP on the subset $\{i : m_i^{(b)} > 0\}$ with effective weights $\omega_i^{(b)} = m_i^{(b)} \omega_i$ to obtain $\hat{\beta}^{*(b)}(\tau)$. (Aggregating duplicate rows via weights $m_i^{(b)}$ reduces the bootstrap LP size by a factor of $1 - e^{-1} \approx 0.632$ while solving the **exact same** objective!)

#### Paired Cluster (Block) Bootstrap
For $G \ge 2$ clusters $\mathcal{C}_1, \dots, \mathcal{C}_G$, for each replication $b = 1, \dots, B$:
1. Draw $G$ cluster indices $(g_1^{(b)}, \dots, g_G^{(b)})$ uniformly with replacement from $\{1, \dots, G\}$, yielding cluster multiplicities $M_g^{(b)} \sim \operatorname{Multinomial}(G; 1/G, \dots, 1/G)$.
2. Assign weight $\omega_i^{(b)} = M_{g(i)}^{(b)} \omega_i$ to every observation $i \in \mathcal{C}_g$ and solve Frisch–Newton on the active observations $\{i : M_{g(i)}^{(b)} > 0\}$ to obtain $\hat{\beta}^{*(b)}(\tau)$.

### 5.3 Wild Bootstrap for Independent Heteroskedastic Data (Feng, He & Hu 2011)

Standard Rademacher residual perturbations ($w_i \in \{-1, +1\}$) are **inconsistent** for quantile regression when $\tau \neq 0.5$ because $\mathbb{P}(w_i |\hat{u}_i| < 0) = 0.5 \neq \tau$. Following Feng, He & Hu (2011, *Biometrika*), define the asymmetric two-point wild perturbation distribution:

$$
w_i^{(b)} =
\begin{cases}
-2\tau, & \text{with probability } \tau, \\
2(1 - \tau), & \text{with probability } 1 - \tau.
\end{cases}
$$

Construct bootstrap outcomes $y_i^{*(b)} = x_i^T \hat{\beta}(\tau) + w_i^{(b)} |\hat{u}_i(\tau)|$ and solve $\hat{\beta}^{*(b)}(\tau) = \arg\min_\beta \sum_{i=1}^n \omega_i \rho_\tau(y_i^{*(b)} - x_i^T \beta)$.

**Exact Moment & Density Verification:**
1. *Zero $\tau$-quantile:* $\mathbb{P}(w_i |\hat{u}_i| < 0) = \mathbb{P}(w_i < 0) = \tau$.
2. *Score matching:* $\mathbb{E}[\psi_\tau(w_i |\hat{u}_i|)] = \tau - \tau = 0$ and $\operatorname{Var}(\psi_\tau(w_i |\hat{u}_i|)) = \tau(1-\tau)$.
3. *Hessian (conditional density) matching:* Because $|u_i|$ has density $f_{|u_i|}(0^+) = 2 f_i(0)$ at $0^+$, both one-sided densities of $u_i^* = w_i |u_i|$ at $0$ match $f_i(0)$ identically:
   $$
   \int_{-\infty}^0 \frac{1}{w}\, dG(w) = \tau \cdot \frac{1}{-2\tau} = -\frac{1}{2}, \qquad
   \int_0^{\infty} \frac{1}{w}\, dG(w) = (1-\tau) \cdot \frac{1}{2(1-\tau)} = +\frac{1}{2},
   $$
   so $f_{u_i^*}(0^-) = f_{u_i^*}(0^+) = \frac{1}{2} \cdot 2 f_i(0) = f_i(0)$.
4. At $\tau = 0.5$, $w_i \in \{-1, +1\}$ reduces identically to the symmetric Rademacher distribution.

### 5.4 Wild Cluster Gradient Bootstrap (Hagemann 2017)

Applying a common Feng–He–Hu residual multiplier $w_g$ across all observations inside cluster $g$ forces identical residual signs within each cluster and is **inconsistent** for clustered quantile regression (Hagemann 2017, *JASA*). Instead, Hagemann (2017) introduces the **wild cluster gradient bootstrap**, which perturbs the quantile regression objective linearly using cluster-level multipliers while keeping the exact empirical within-cluster sign correlation intact.

For each replication $b = 1, \dots, B$:
1. Draw $G$ independent mean-zero, unit-variance cluster multipliers $W_1^{(b)}, \dots, W_G^{(b)}$:
   - **Rademacher (default):** $W_g \in \{-1, +1\}$ with probability $1/2$ each ($\mathbb{E}[W_g] = 0, \operatorname{Var}(W_g) = 1$).
   - **Mammen (1993) two-point:** $W_g = \frac{1 - \sqrt{5}}{2}$ with probability $\frac{\sqrt{5}+1}{2\sqrt{5}}$ and $W_g = \frac{1 + \sqrt{5}}{2}$ with probability $\frac{\sqrt{5}-1}{2\sqrt{5}}$ ($\mathbb{E}[W_g] = 0, \operatorname{Var}(W_g) = 1, \mathbb{E}[W_g^3] = 1$).
   - **Standard normal:** $W_g \sim \mathcal{N}(0, 1)$.
2. Compute the cluster perturbation gradient (with optional small-sample factor $\kappa_{\text{dof}} = \sqrt{G/(G-1)}$ when `small_sample_dof = true`, else $1$):
   $$
   \gamma^{(b)}(\tau) = \kappa_{\text{dof}} \sum_{g=1}^G W_g^{(b)} S_g(\tau), \qquad
   S_g(\tau) = \sum_{i \in \mathcal{C}_g} \omega_i a_i(\tau) x_i, \qquad
   a_i(\tau) = d_i(\tau) - (1 - \tau) \in \partial \rho_\tau(\hat{u}_i(\tau)).
   $$
3. Solve the perturbed Frisch–Newton LP (Section 3.1) with $b^{(b)} = (1 - \tau) X^T \mathbf{1}_n - \gamma^{(b)}(\tau)$:
   $$
   \hat{\beta}^{*(b)}(\tau) = \arg\min_{\beta \in \mathbb{R}^p}
   \left\{ \sum_{i=1}^n \omega_i \rho_\tau(y_i - x_i^T \beta) - \beta^T \gamma^{(b)}(\tau) \right\}.
   $$

**Bahadur Representation Verification:** Expanding the subgradient optimality condition $-\sum_{i=1}^n \omega_i x_i \psi_\tau(y_i - x_i^T \hat{\beta}^*) - \gamma^{(b)}(\tau) \approx 0$ around $\hat{\beta}(\tau)$ gives

$$
\sqrt{n}\big(\hat{\beta}^{*(b)}(\tau) - \hat{\beta}(\tau)\big)
= +H(\tau)^{-1} \frac{1}{\sqrt{n}} \sum_{g=1}^G W_g^{(b)} S_g(\tau) + o_p(1),
$$

whose conditional covariance given the data equals $H(\tau)^{-1}\!\left(\frac{1}{n}\sum_{g=1}^G S_g(\tau) S_g(\tau)^T\right) H(\tau)^{-1}$ without estimating conditional densities or selecting a kernel bandwidth.

**Process-Level Simultaneous Inference:** Using the **same** cluster weights $(W_1^{(b)}, \dots, W_G^{(b)})$ across all $\tau \in \mathcal{T}$ in replication $b$ preserves cross-quantile dependence and yields asymptotically valid simultaneous uniform confidence bands over $\mathcal{T}$ (Hagemann 2017, Theorem 3.1).

**Small-$G$ Dual Feasibility Safeguard:** Whenever a finite-sample perturbation $\gamma^{(b)}$ exits the dual feasible polytope $\{X^T d - (1-\tau) X^T \mathbf{1}_n : d \in [0, 1]^n\}$, the solver detects infeasibility cleanly (`QregError::InfeasibleProblem`), increments `failed_draws`, and excludes the infeasible draw from the empirical bootstrap covariance rather than returning corrupted coefficients.

### 5.5 Bootstrap Covariance, Degrees of Freedom, and Confidence Intervals

Given $B_{\text{ok}}$ valid bootstrap draws $\{\hat{\beta}^{*(b)}\}_{b=1}^{B_{\text{ok}}}$, compute mean $\bar{\beta}^*$ and sample covariance using Welford's online algorithm:

$$
\widehat{\operatorname{Cov}}_{\text{boot}}(\hat{\beta})
= c_{\text{dof}}^{\text{boot}} \cdot \frac{1}{B_{\text{ok}} - 1} \sum_{b=1}^{B_{\text{ok}}}
\big(\hat{\beta}^{*(b)} - \bar{\beta}^*\big)\big(\hat{\beta}^{*(b)} - \bar{\beta}^*\big)^T,
$$

where $c_{\text{dof}}^{\text{boot}} = \frac{G}{G - 1}$ for `PairedCluster` with `small_sample_dof = true`, and $1$ otherwise (note: `WildClusterHagemann` already applies $\kappa_{\text{dof}} = \sqrt{G/(G-1)}$ inside $\gamma^{(b)}$).

Optional robust IQR scale (recommended by Chernozhukov, Fernández-Val & Melly 2013 for heavy-tailed quantile bootstrap distributions):

$$
\widehat{\text{SE}}_{\text{IQR}, j} = \frac{Q_{0.75}\big(\{\hat{\beta}_j^{*(b)}\}\big) - Q_{0.25}\big(\{\hat{\beta}_j^{*(b)}\}\big)}{\Phi^{-1}(0.75) - \Phi^{-1}(0.25)}
= \frac{\text{IQR}_j^*}{1.3489795003921634}.
$$

Pointwise two-sided $(1 - \alpha)$ confidence intervals and $p$-values use:
- Normal critical value $z_{1-\alpha/2}$ when `small_sample_dof = false`;
- Student-$t$ critical value $t_{\text{df}, 1-\alpha/2}$ when `small_sample_dof = true`, with $\text{df} = G - 1$ for clustered estimators and $\text{df} = n - p$ for unclustered estimators.

---

## 6. Counterfactual Distribution Decomposition (Chernozhukov, Fernández-Val & Melly 2013)

### 6.1 Counterfactual Functional

Consider two populations $j \in \{0, 1\}$ (for example, $j = 0$ non-union workers or base period, $j = 1$ union workers or target period) with observed samples $\{(y_{ji}, x_{ji}, \omega_{ji})\}_{i=1}^{n_j}$, covariate distributions $F_{X_j}$, and conditional outcome distributions $F_{Y_j \mid X_j}(y \mid x)$.

The counterfactual distribution combining the conditional outcome distribution (wage structure) of population $j$ with the covariate distribution (composition) of population $k$ is

$$
F_{Y\langle j \mid k \rangle}(y) = \int_{\mathcal{X}_k} F_{Y_j \mid X_j}(y \mid x)\, dF_{X_k}(x), \qquad j, k \in \{0, 1\},
$$

assumed well-defined under the support condition $\operatorname{supp}(X_k) \subseteq \operatorname{supp}(X_j)$. The corresponding counterfactual quantile function is its left-continuous generalized inverse:

$$
Q_{Y\langle j \mid k \rangle}(\tau) = F_{Y\langle j \mid k \rangle}^{-1}(\tau) = \inf\big\{ y \in \mathbb{R} : F_{Y\langle j \mid k \rangle}(y) \ge \tau \big\}, \qquad \tau \in (0, 1).
$$

### 6.2 Quantile Regression Estimator of $F_{Y\langle j \mid k \rangle}$ and $Q_{Y\langle j \mid k \rangle}$

By the integral probability transform identity, for any conditional quantile function $u \mapsto Q_{Y_j \mid X_j}(u \mid x)$,

$$
F_{Y_j \mid X_j}(y \mid x) = \int_0^1 \mathbf{1}\!\left\{ Q_{Y_j \mid X_j}(u \mid x) \le y \right\} du.
$$

Given a strictly increasing regression quantile grid $\mathcal{U} = \{u_1 < u_2 < \dots < u_M\} \subset (0, 1)$ with normalized quadrature weights $w_1, \dots, w_M > 0$ ($\sum_{m=1}^M w_m = 1$) and linear QR estimates $\hat{\beta}_j(u_m)$ on sample $j$:

$$
\hat{F}_{Y_j \mid X_j}(y \mid x) = \sum_{m=1}^M w_m \, \mathbf{1}\!\left\{ x^T \hat{\beta}_j(u_m) \le y \right\}.
$$

**Supported Quadrature Rules:**
1. **`Equal` (default, matching Melly 2005 & R `Counterfactual`):** $w_m = 1/M$ on grid $u_m = m/(M+1)$ (for $M = 19$, $u_m = 0.05, 0.10, \dots, 0.95$; for $M = 99$, $0.01, \dots, 0.99$).
2. **`Trapezoidal`:** $w_1 = \frac{u_1 + u_2}{2}$, $w_m = \frac{u_{m+1} - u_{m-1}}{2}$ for $2 \le m \le M-1$, $w_M = 1 - \frac{u_{M-1} + u_M}{2}$, so $\sum_{m=1}^M w_m = 1$ exactly for arbitrary non-uniform grids.
3. **`Trimmed { epsilon }` (CFM 2013, Section 3.1):** Evaluates on $u_m \in [\varepsilon, 1 - \varepsilon]$ via
   $$
   \hat{F}_{Y_j \mid X_j}^{\text{trim}}(y \mid x) = \varepsilon + (1 - 2\varepsilon) \sum_{m=1}^M \tilde{w}_m \, \mathbf{1}\!\left\{ x^T \hat{\beta}_j(u_m) \le y \right\},
   $$
   valid for all evaluation quantiles $\tau \in (\varepsilon, 1 - \varepsilon)$.

**Automatic Monotone Rearrangement:** Because $y \mapsto \mathbf{1}\{x^T \hat{\beta}_j(u_m) \le y\}$ is non-decreasing for every $m$, $\hat{F}_{Y_j \mid X_j}(y \mid x)$ is guaranteed to be a valid, non-decreasing CDF even when the fitted quantile curves $u \mapsto x^T \hat{\beta}_j(u)$ cross (Chernozhukov, Fernández-Val & Galichon 2010).

Integrating over the empirical covariate distribution $\hat{F}_{X_k}$ with normalized observation weights $\bar{\omega}_{ki} = \omega_{ki} / \sum_{\ell=1}^{n_k} \omega_{k\ell}$ yields

$$
\hat{F}_{Y\langle j \mid k \rangle}(y)
= \sum_{i=1}^{n_k} \sum_{m=1}^M \bar{\omega}_{ki} w_m \, \mathbf{1}\!\left\{ x_{ki}^T \hat{\beta}_j(u_m) \le y \right\}.
$$

**Exact Inversion Algorithm (Zero $y$-Grid Error):** Notice that $\hat{F}_{Y\langle j \mid k \rangle}(y)$ is an exact discrete distribution supported on the $n_k M$ values $\mathcal{S}_{j|k} = \{ x_{ki}^T \hat{\beta}_j(u_m) : 1 \le i \le n_k,\; 1 \le m \le M \}$ with weights $p_{i,m} = \bar{\omega}_{ki} w_m$. Sorting $\mathcal{S}_{j|k}$ once in $O(n_k M \log(n_k M))$ time computes $\hat{Q}_{Y\langle j \mid k \rangle}(\tau)$ **exactly** (to IEEE-754 precision) for every $\tau \in \mathcal{T}_{\text{eval}}$ via a single linear scan of cumulative weights.

### 6.3 Exact Quantile Decomposition Identities

For every evaluation quantile $\tau \in \mathcal{T}_{\text{eval}} \subset (0, 1)$:

**Reference Group 0 Order (Default, using $F_{Y\langle 0 \mid 1 \rangle}$):**

$$
\underbrace{\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)}_{\hat{\Delta}_{\text{Total}}(\tau)}
= \underbrace{\Big[\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau)\Big]}_{\hat{\Delta}_{\text{Structure}}(\tau)\text{ (Coefficients / Unexplained)}}
+ \underbrace{\Big[\hat{Q}_{Y\langle 0 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\Big]}_{\hat{\Delta}_{\text{Composition}}(\tau)\text{ (Characteristics / Explained)}}.
$$

**Reference Group 1 Order (Reverse, using $F_{Y\langle 1 \mid 0 \rangle}$):**

$$
\hat{\Delta}_{\text{Total}}(\tau)
= \underbrace{\Big[\hat{Q}_{Y\langle 1 \mid 0 \rangle}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\Big]}_{\hat{\Delta}_{\text{Structure}}^{\text{rev}}(\tau)}
+ \underbrace{\Big[\hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau) - \hat{Q}_{Y\langle 1 \mid 0 \rangle}(\tau)\Big]}_{\hat{\Delta}_{\text{Composition}}^{\text{rev}}(\tau)}.
$$

In both orders, $\hat{\Delta}_{\text{Total}}(\tau) = \hat{\Delta}_{\text{Structure}}(\tau) + \hat{\Delta}_{\text{Composition}}(\tau)$ holds identically. We also report the raw empirical gap $\hat{\Delta}_{\text{Emp}}(\tau) = Q^{\text{emp}}_{Y_1}(\tau) - Q^{\text{emp}}_{Y_0}(\tau)$ and the model specification residual

$$
\hat{\Delta}_{\text{Spec}}(\tau) = \hat{\Delta}_{\text{Emp}}(\tau) - \hat{\Delta}_{\text{Total}}(\tau)
= \big(Q^{\text{emp}}_{Y_1}(\tau) - \hat{Q}_{Y\langle 1 \mid 1 \rangle}(\tau)\big) - \big(Q^{\text{emp}}_{Y_0}(\tau) - \hat{Q}_{Y\langle 0 \mid 0 \rangle}(\tau)\big).
$$

### 6.4 Bootstrap Uniform Confidence Bands and Functional Hypothesis Tests (CFM 2013, Section 5)

Using $B$ paired (or cluster-block) bootstrap draws resampled simultaneously within groups $0$ and $1$, let $\hat{\Delta}^{*(b)}(\tau)$ denote the $b$-th bootstrap realization of a decomposition effect $\hat{\Delta}(\tau) \in \{\hat{\Delta}_{\text{Total}}, \hat{\Delta}_{\text{Structure}}, \hat{\Delta}_{\text{Composition}}\}$ over $\tau \in \mathcal{T}_{\text{eval}}$.

1. **Pointwise Scale Estimators:**
   - Standard deviation: $\hat{\sigma}_{\text{sd}}(\tau) = \sqrt{\frac{1}{B-1}\sum_{b=1}^B (\hat{\Delta}^{*(b)}(\tau) - \bar{\Delta}^*(\tau))^2}$.
   - CFM Algorithm 1 robust IQR scale (default): $\hat{\sigma}_{\text{IQR}}(\tau) = \frac{Q_{0.75}^*(\tau) - Q_{0.25}^*(\tau)}{1.3489795003921634}$.
   Let $\hat{\sigma}(\tau)$ denote the selected scale (guarded with floor $10^{-15}$).
2. **Simultaneous $(1 - \alpha)$ Uniform Confidence Band:**
   Compute the studentized supremum statistic for each bootstrap replication $b = 1, \dots, B$:
   $$
   t^{*(b)} = \max_{\tau \in \mathcal{T}_{\text{eval}}} \frac{\big|\hat{\Delta}^{*(b)}(\tau) - \hat{\Delta}(\tau)\big|}{\hat{\sigma}(\tau)}.
   $$
   Let $\hat{c}_{1-\alpha} = Q_{1-\alpha}\big(\{t^{*(1)}, \dots, t^{*(B)}\}\big)$. The simultaneous $(1-\alpha)$ uniform band is
   $$
   \Big[\hat{\Delta}(\tau) - \hat{c}_{1-\alpha}\hat{\sigma}(\tau),\;\; \hat{\Delta}(\tau) + \hat{c}_{1-\alpha}\hat{\sigma}(\tau)\Big], \qquad \forall \tau \in \mathcal{T}_{\text{eval}}.
   $$
3. **Functional Hypothesis Tests (Kolmogorov–Smirnov and Cramér–von Mises):**
   - **Null of Zero Effect** ($H_0: \Delta(\tau) = 0 \; \forall \tau \in \mathcal{T}_{\text{eval}}$):
     $$
     T_{\text{KS}}^{0} = \max_{\tau \in \mathcal{T}_{\text{eval}}} \frac{|\hat{\Delta}(\tau)|}{\hat{\sigma}(\tau)}, \qquad
     T_{\text{CMS}}^{0} = \frac{1}{|\mathcal{T}_{\text{eval}}|} \sum_{\tau \in \mathcal{T}_{\text{eval}}} \left(\frac{\hat{\Delta}(\tau)}{\hat{\sigma}(\tau)}\right)^2,
     $$
     with bootstrap $p$-values
     $$
     p_{\text{KS}} = \frac{1}{B} \sum_{b=1}^B \mathbf{1}\!\left\{ t^{*(b)} \ge T_{\text{KS}}^{0} \right\}, \qquad
     p_{\text{CMS}} = \frac{1}{B} \sum_{b=1}^B \mathbf{1}\!\left\{ \frac{1}{|\mathcal{T}_{\text{eval}}|} \sum_{\tau} \left(\frac{\hat{\Delta}^{*(b)}(\tau) - \hat{\Delta}(\tau)}{\hat{\sigma}(\tau)}\right)^2 \ge T_{\text{CMS}}^{0} \right\}.
     $$
   - **Null of Constant / Location-Shift Effect** ($H_0: \Delta(\tau) = \bar{\Delta} \; \forall \tau \in \mathcal{T}_{\text{eval}}$, where $\bar{\Delta} = |\mathcal{T}_{\text{eval}}|^{-1}\sum_{\tau} \hat{\Delta}(\tau)$):
     Let $\hat{D}(\tau) = \hat{\Delta}(\tau) - \bar{\Delta}$ and $\hat{D}^{*(b)}(\tau) = \hat{\Delta}^{*(b)}(\tau) - \bar{\Delta}^{*(b)}$. Compute
     $$
     T_{\text{KS}}^{\text{const}} = \max_{\tau} \frac{|\hat{D}(\tau)|}{\hat{\sigma}(\tau)}, \qquad
     T_{\text{CMS}}^{\text{const}} = \frac{1}{|\mathcal{T}_{\text{eval}}|} \sum_{\tau} \left(\frac{\hat{D}(\tau)}{\hat{\sigma}(\tau)}\right)^2,
     $$
     compared against the centered bootstrap realizations $\hat{D}^{*(b)}(\tau) - \hat{D}(\tau)$.
   - **Null of First-Order Stochastic Dominance** ($H_0^+: \Delta(\tau) \ge 0 \; \forall \tau$ and $H_0^-: \Delta(\tau) \le 0 \; \forall \tau$):
     $$
     T_{\text{KS}}^{+} = \max_{\tau} \frac{\max(-\hat{\Delta}(\tau), 0)}{\hat{\sigma}(\tau)}, \qquad
     T_{\text{CMS}}^{+} = \frac{1}{|\mathcal{T}_{\text{eval}}|} \sum_{\tau} \left(\frac{\max(-\hat{\Delta}(\tau), 0)}{\hat{\sigma}(\tau)}\right)^2,
     $$
     compared against the corresponding one-sided statistics on the centered bootstrap process $\hat{\Delta}^{*(b)}(\tau) - \hat{\Delta}(\tau)$.

---

## 7. Numerical Stability, Edge Cases, and IEEE-754 Safeguards

### 7.1 Linear Algebra Solvers and Fallbacks

1. **Normal Equations ($M = X^T Q X \in \mathbb{R}^{p \times p}$):**
   - Primary solver: Cholesky factorization $M = L L^T$ ($O(p^3/3)$ flops).
   - Automatic near-boundary stabilization: as $d_i \to 0$ or $s_i \to 0$ near convergence, diagonal weights $q_i$ span many orders of magnitude and $M$ can lose numerical positive definiteness. If Cholesky fails at pivot $k$ ($M_{kk} - \sum_{j<k} L_{kj}^2 \le 10^{-15} \max(1, \|M\|_\infty)$), apply adaptive diagonal shift $\delta_k I$ (modified Cholesky, starting at $\delta = 10^{-12} \max_j M_{jj}$ and scaling by $10\times$ up to $10^{-4} \max_j M_{jj}$) followed by **diagonal-pivoted $P^T M P = L D L^T$** or **Householder QR on $Q^{1/2} X$** (which works directly on $\sqrt{\kappa(M)}$ rather than $\kappa(M)$).
2. **Initial OLS and Rank Detection:**
   - Compute $\beta^{(0)}$ via **Householder QR with column pivoting** ($X P = Q_R R$).
   - Effective numerical rank: count diagonal pivots $|R_{jj}| > \max(n, p) \cdot \varepsilon_{\text{mach}} \cdot |R_{11}|$. If $\operatorname{rank}(X) < p$, return `QregError::RankDeficient`.
3. **Accumulation and Reductions:**
   - **Kahan compensated summation** for check-loss totals, inner products $d^T z + s^T w$, and $X^T Q X$ outer products when $n \ge 10^4$.
   - **Welford online algorithm** for sample mean, variance, and bootstrap covariance matrices to prevent catastrophic cancellation.
   - **Acklam / Wichura rational approximation** for $\Phi^{-1}(p)$ accurate to $|\text{err}| < 1.15 \times 10^{-9}$ refined by two Halley / Newton steps on $\Phi(z) - p = 0$ to full IEEE-754 machine precision ($< 10^{-15}$).
   - **Log-sum-exp** stabilization wherever log-likelihoods or extreme tail ratios are evaluated.

### 7.2 Edge Cases

| Condition | Detection & Behavior |
|---|---|
| $\tau \notin (0, 1)$ or non-finite | Return `Err(QregError::InvalidQuantile { tau })` |
| Non-finite (`NaN`, `±Inf`) in $y$, $X$, $\omega$, or $\gamma$ | Return `Err(QregError::NonFiniteInput { context, index })` |
| $\omega_i \le 0$ | Return `Err(QregError::InvalidWeights { index, value })` |
| $n \le p$ or $p = 0$ | Return `Err(QregError::InsufficientObservations { n, p })` |
| Collinear / rank-deficient $X$ | Return `Err(QregError::RankDeficient { context, rank, cols })` |
| $G < 2$ clusters for clustered SE/bootstrap | Return `Err(QregError::InsufficientClusters { clusters, min_required: 2 })` |
| Degenerate residuals ($\hat{s} = 0$) in Powell SE | Return `Err(QregError::SingularMatrix { context })` |
| Extreme $\tau$ where $\tau \pm h_n \notin (0, 1)$ | Halve $h_n$ recursively until $[\tau - h_n, \tau + h_n] \subset (0, 1)$ |
| Multiple LP optima (non-unique vertex) | Interior-point converges to the analytic center of the optimal face (strictly interior to the face, matching Portnoy–Koenker `rq.fit.fnb`); check-loss value is unique |
| Unweighted vs. weighted quantiles | Weighted quantiles use exact left-continuous inverse $\inf\{y : \sum_{y_i \le y} \bar{\omega}_i \ge \tau\}$ |

---

## 8. Algorithmic Complexity

Let $T_{\text{IP}}$ be the number of interior-point iterations (typically $10$–$25$, growing as $O(\log n)$ empirically and $O(\sqrt{n} \log(1/\varepsilon))$ in worst-case barrier theory), $K = |\mathcal{T}|$, $M = |\mathcal{U}|$, and $C_{\text{cores}}$ the available CPU threads.

| Component | Time Complexity | Working Memory |
|---|---|---|
| Direct Frisch–Newton (`fit_frisch_newton`) | $O\big(T_{\text{IP}} (n p^2 + p^3)\big)$ | $O(n + p^2)$ |
| Preprocessed Frisch–Newton (`fit_frisch_newton_preprocessed`) | $O\big(n p + T_{\text{IP}} (n^{2/3} p^{7/3} + p^3)\big)$ | $O(n + p^2)$ |
| Full Quantile Process ($K$ quantiles, parallel) | $O\big(\frac{K}{C_{\text{cores}}} T_{\text{IP}} (n p^2 + p^3)\big)$ (or preprocessed) | $O(K(n + p) + C_{\text{cores}} n)$ |
| Powell (1991) Kernel Sandwich (unclustered / clustered) | $O(n p^2 + p^3 + n \log n)$ | $O(n + G p + p^2)$ |
| Paired / Wild / Wild Cluster Bootstrap ($B$ reps, parallel) | $O\big(\frac{B}{C_{\text{cores}}} T_{\text{IP}} (n p^2 + p^3)\big)$ | $O(B p + C_{\text{cores}} n)$ |
| CFM (2013) Point Decomposition ($M$ QR fits per group + exact inversion) | $O\big(\frac{M}{C_{\text{cores}}} T_{\text{IP}} (n p^2) + n_k M \log(n_k M)\big)$ | $O(n_k M + M p)$ |
| CFM (2013) Bootstrap ($B$ reps, parallel) | $O\big(\frac{B}{C_{\text{cores}}} [M T_{\text{IP}} n p^2 + n_k M \log(n_k M)]\big)$ | $O(B K + C_{\text{cores}} n_k M)$ |

---

## 9. Benchmark Dataset Specification and Parity Targets

### 9.1 CPS-Style Mincer Wage Panel DGP

Two deterministic datasets are specified for benchmarking and cross-package parity verification (R `quantreg` + `Counterfactual`; Python `statsmodels.regression.quantile_regression.QuantReg`):

- **Full Benchmark Panel:** $N = 50{,}000$, $p = 10$, $G = 50$ clusters, $K = 19$ quantiles ($\tau \in \{0.05, 0.10, \dots, 0.95\}$).
- **Parity Verification Panel:** $N = 2{,}000$, $p = 10$, $G = 50$ clusters, $K = 19$ quantiles.

**Covariate Vector $x_i \in \mathbb{R}^{10}$:**
1. `intercept` $= 1$
2. `education` $\in [8, 20]$ (years of schooling)
3. `experience` $\in [0, 45]$ (potential labor market experience)
4. `experience_sq` $= \text{experience}^2 / 100$
5. `tenure` $\in [0, \text{experience}]$ (job tenure in years)
6. `union` $\in \{0, 1\}$ (union membership indicator; also the CFM decomposition group $j \in \{0, 1\}$, leaving $p_{\text{cf}} = 9$ covariates within each group)
7. `female` $\in \{0, 1\}$
8. `married` $\in \{0, 1\}$
9. `metro` $\in \{0, 1\}$
10. `fulltime` $\in \{0, 1\}$

**Location-Scale Clustered DGP:**
For observation $i$ in cluster $g(i) \in \{0, \dots, 49\}$:

$$
\log w_{ig} = x_{ig}^T \beta_{\text{loc}} + \sigma(x_{ig}) \big(\eta_g + \nu_{ig}\big),
$$

where $\eta_g \sim \mathcal{N}(0, \sigma_\eta^2)$ induces non-trivial intraclass correlation across the 50 state clusters, $\nu_{ig}$ is a skewed heavy-tailed innovation (Student-$t$ or centered log-normal mixture), and $\sigma(x_{ig}) > 0$ depends positively on `education` and negatively on `union` (capturing the empirical labor-economics stylized fact that unionization compresses wage dispersion while higher education widens upper-tail inequality). Consequently, true quantile slopes vary substantially across $\tau \in [0.05, 0.95]$, and the CFM (2013) union–non-union decomposition exhibits distinct non-constant structure and composition effects across the wage distribution.

### 9.2 Parity Tolerance Targets

Against reference implementations (R `quantreg::rq(..., method = "fn")` / Python `statsmodels`):
- **Quantile regression coefficients:** $\max_{k, j} |\hat{\beta}_{\text{rust}, j}(\tau_k) - \hat{\beta}_{\text{ref}, j}(\tau_k)| < 10^{-6}$ (on strictly unique interior-point solutions).
- **Check-loss objective:** $|\hat{V}_{\text{rust}}(\tau_k) - \hat{V}_{\text{ref}}(\tau_k)| < 10^{-4}$ (and relative difference $< 10^{-9}$).

---

## 10. Academic References

1. **Koenker, R., & Bassett, G., Jr. (1978).** Regression Quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
2. **Portnoy, S., & Koenker, R. (1997).** The Gaussian Hare and the Laplacian Tortoise: Computability of Squared-Error versus Absolute-Error Estimators. *Statistical Science*, 12(4), 279–300. https://doi.org/10.1214/ss/1030037960
3. **Powell, J. L. (1991).** Estimation of Monotonic Regression Models under Quantile Restrictions. In W. A. Barnett, J. Powell, & G. E. Tauchen (Eds.), *Nonparametric and Semiparametric Methods in Econometrics and Statistics* (pp. 357–384). Cambridge University Press.
4. **Chernozhukov, V., Fernández-Val, I., & Melly, B. (2013).** Inference on Counterfactual Distributions. *Econometrica*, 81(6), 2205–2268. https://doi.org/10.3982/ECTA10582
5. **Mehrotra, S. (1992).** On the Implementation of a Primal-Dual Interior Point Method. *SIAM Journal on Optimization*, 2(4), 575–601. https://doi.org/10.1137/0802028
6. **Hall, P., & Sheather, S. J. (1988).** On the Distribution of a Studentized Quantile. *Journal of the Royal Statistical Society: Series B (Methodological)*, 50(3), 381–391.
7. **Bofinger, E. (1975).** Estimation of a Density Function Using Order Statistics. *Australian Journal of Statistics*, 17(1), 1–7.
8. **Koenker, R., & Machado, J. A. F. (1999).** Goodness of Fit and Related Inference Processes for Quantile Regression. *Journal of the American Statistical Association*, 94(448), 1296–1310.
9. **Koenker, R. (2005).** *Quantile Regression*. Econometric Society Monographs No. 38. Cambridge University Press.
10. **Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010).** Quantile and Probability Curves Without Crossing. *Econometrica*, 78(3), 1093–1125.
11. **Feng, X., He, X., & Hu, J. (2011).** Wild Bootstrap for Quantile Regression. *Biometrika*, 98(4), 995–999.
12. **Parente, P. M. D. C., & Santos Silva, J. M. C. (2016).** Quantile Regression with Clustered Data. *Journal of Econometric Methods*, 5(1), 1–15.
13. **Hagemann, A. (2017).** Cluster-Robust Bootstrap Inference in Quantile Regression Models. *Journal of the American Statistical Association*, 112(517), 446–456.
14. **Melly, B. (2005).** Decomposition of Differences in Distribution Using Quantile Regression. *Labour Economics*, 12(4), 577–590.
