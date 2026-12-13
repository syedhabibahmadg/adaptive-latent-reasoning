# Mathematical formulation

## Decision problem

Let a fixed generator expose answer predictions $a_1,\ldots,a_H$ along a single trajectory. Prefix state $s_j$ contains only information available by exit $j$. For labeled calibration item $(x,y)$, define $R_j=\mathbf1[a_j=y]$. Choose a stopping time $\tau$ to maximize $\mathbb E[R_\tau-\lambda(\tau-1)]$. For a nonnegative price the corresponding constrained problem controls expected additional evaluations. Negative grid prices are diagnostic subsidies used to trace larger budget points.

The ideal recursion is $V_H(s_H)=\mathbb E[R_H\mid s_H]$ and $V_j(s_j)=\max\{\mathbb E[R_j\mid s_j],\mathbb E[V_{j+1}\mid s_j]-\lambda\}$. The implementation fits a separate ridge model per exit. Start with realized utility $U_H=R_H$. Regress $U_{j+1}-R_j-\lambda$ on features of $s_j$. Set $U_j=U_{j+1}-\lambda$ when predicted gain is positive and $U_j=R_j$ otherwise. At inference use the frozen regressors and stop at the first nonpositive prediction, or the cap. Calibration labels and suffix states are used only to construct training targets. The same calibration records fit every horizon, so continuation targets can inherit in-sample optimism.

## Conditional flow

An item specifies a start node and two modular increments at each stage. A hidden binary vector selects one increment per stage. Evidence for bit $b_i$ is Gaussian with mean $2b_i-1$ and variance $\sigma^2$. The label is the terminal node. For each candidate $b$, let $c_b$ concatenate one-hot states of the induced path. Under the model's unit noise assumption, $\pi_b(x)\propto\exp\sum_i e_i(2b_i-1)$. Interpolate $Z_t=(1-t)\epsilon+t c_B$ with independent standard Gaussian $\epsilon$ and $B\sim\pi(x)$. Because $\|c_b\|^2=L$ for all candidates,
$w_b(z,t)\propto\pi_b(x)\exp[t\langle z,c_b\rangle/(1-t)^2]$.
The exact conditional velocity is $(\sum_b w_b c_b-z)/(1-t)$ by conditional expectation of $c_B-\epsilon$. Each exit reads the endpoint marginal of $w$. Euler uses a fixed grid with eight calls, from $t=0$ to $7/8$, so the formula is never evaluated at the singular endpoint.

## Bayes ceiling and complexity

With correct observation likelihood, $a_1$ is a Bayes-optimal endpoint decision because $Z_0$ is independent of the true path conditional on input. Every later stopped answer is a function of $(x,Z_0)$ and cannot improve expected zero-one accuracy. Conditional on $x$, its expected success is a convex combination of endpoint probabilities, bounded by their maximum. This gives a testbed in which adaptive allocation should avoid excess compute and answer reversals. On the evidence shift, the unit-variance likelihood can be misspecified and the ceiling argument no longer identifies the implemented direct baseline with the Bayes rule.

Enumeration costs $O(2^L L)$ time per call and $O(2^L L+7L)$ working memory with an online loop. The source stores all $H$ snapshots for counterfactual replay, adding $O(HL)$ space per item. Ridge fitting by normal equations over $N$ items and $p$ features costs $O(H(Np^2+p^3))$ per price. Stop scoring costs $O(p)$ per checked prefix. Endpoint propagation alone admits an $O(7L)$ dynamic program, so the enumerated flow serves as a controlled diagnostic without a scalability claim.
