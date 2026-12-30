# Shifted and tilted Inclusion-PG

For a fixed state let $p$ be a differentiable categorical target, $s_a=\nabla\log p_a$
its score on the target support and $r_a$ a fixed deterministic reward. Draw $G$ actions
independently with replacement from $\pi$, with $\pi_a>0$ wherever $p_a>0$. Ignore terms
outside the target support. Hold the proposal, baseline and estimator weights fixed when
differentiating the target log probabilities.

## Unbiasedness

Write $I_a$ for observing action $a$ at least once. Its expectation is
$q_a=1-(1-\pi_a)^G$. For any finite shift $b$ independent of the draws given the state,
condition on $b$ and use $E[I_a/q_a]=1$ to obtain

$$
E[\hat g_b\mid b]
=E\left[\sum_a I_a\frac{p_a(r_a-b)}{q_a}s_a\mid b\right]
=\nabla J-b\nabla\sum_a p_a=\nabla J,
\qquad J=\sum_a p_a r_a.
$$

The proposal can depend on the current target. The numerator always uses $p$, and the
denominator always uses the actual sampling law. Clipping the ratio invalidates the proof.

## Risk and optimal shift

For $a\ne c$, inclusion-exclusion gives
$q_{ac}=1-(1-\pi_a)^G-(1-\pi_c)^G+(1-\pi_a-\pi_c)^G$. Set $q_{aa}=q_a$.
The error is a sum with scalar factors $I_a/q_a-1$. Their second moments are
$q_{ac}/(q_a q_c)-1$. Taking inner products with $K_{ac}=s_a^\top s_c$ gives

$$
M_{ac}=p_a p_c K_{ac}\left(\frac{q_{ac}}{q_a q_c}-1\right),\qquad
E\|\hat g_b-\nabla J\|^2=(r-b\mathbf1)^\top M(r-b\mathbf1)=A b^2-2B b+C,
$$

$$
A=\mathbf1^\top M\mathbf1,\quad B=\mathbf1^\top M r,\quad C=r^\top M r.
$$

$A$ is the expected squared norm of the estimator for unit rewards. If any action with
positive target mass has a nonzero score, the event that every draw equals that action has
positive probability and a nonzero estimate. Hence $A>0$, the quadratic is strictly convex,
and $b^*_\theta=B/A$. The excess risk at any other shift is $A(b-b^*_\theta)^2$.
If all scores vanish, all shifts tie and the implementation returns zero.

For categorical logits, $s_a=e_a-p$, so the same ratio with
$K^{\rm logit}_{ac}=\delta_{ac}-p_a-p_c+\|p\|^2$ gives $b^*_{\rm logit}$.
It requires all action rewards, zero pilot groups and no parameter Gram. When all rewards
and scores are affordable, the exact gradient itself is also an option.

For binary rewards with a single positive label $y$, $B$ is column $y$'s sum in $M$.
The logit optimum saves $B^2/A$ in logit space. In parameter space it improves on zero
exactly when $b^*_{\rm logit}(2b^*_\theta-b^*_{\rm logit})>0$. No statewise improvement
is guaranteed. With zero shift, risk reduces to $p_y^2 K_{yy}(1-q_y)/q_y$.
Heating raises coverage for sufficiently rare labels and lowers it for common labels.
Exactly uniform policies are invariant to temperature.

## Why a same-group mean can be biased

For $\bar r=G^{-1}\sum_i r_{A_i}$ and $\mu=\pi^\top r$, condition on the first draw.
If it equals $a$ then $I_a=1$, otherwise the remaining $G-1$ draws must include $a$.
By exchangeability,

$$
E[I_a\bar r/q_a]=\mu+\frac{\pi_a(1-\pi_a)^{G-1}}{q_a}(r_a-\mu).
$$

The second term depends on the action and generally survives the score sum. At $G=1$
the estimator with this baseline is identically zero. Use an independent group or
cross-fit across whole groups. A slotwise leave-one-out baseline can still depend on
the inclusion event and duplicate counts. Splitting draws into independent folds works
when each held-out estimator uses its own fold size for $q$.

## NumPy example

~~~python
import numpy as np
import video_verifier_kit as kit

p = np.array([.42, .22, .14, .10, .07, .05])
r = np.array([.25, .5, .75, 1., .25, 0.])
pi = kit.tilted_proposal(p, 1.5)
b = kit.optimal_inclusion_shift(p, r, 4, proposal_probs=pi)
actions = np.random.default_rng(42).choice(len(p), 4, p=pi)
w = kit.shifted_inclusion_pg_weights(p, r[actions], actions, proposal_probs=pi, shift=b)
scores = np.eye(len(p)) - p
gradient = w @ scores[actions]
audit = kit.exhaustive_generalized_inclusion_audit(
    p, r, scores @ scores.T, 4, proposal_probs=pi, shift=b,
)
~~~

Pass all $K$ rewards to the optimizer, analytical MSE and audit. The weight functions
take the $G$ sampled rewards. Use the sum of weighted scores, or call
`compute_advantages('shifted_inclusion_pg', ...)` for the group mean convention.
The exhaustive audit accepts one state with at most 16,384 ordered tuples. It checks
$Kp=0$ numerically and compares coefficients to $p_a(r_a-b)$, an equivalent
representation of the target that avoids roundoff from a null direction of $K$.
