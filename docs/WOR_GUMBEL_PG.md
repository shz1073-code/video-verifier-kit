# Policy gradients without replacement

Run `vvkit wor-demo` with just NumPy. Each row contains G distinct action IDs
in descending perturbed-score order. Pass **sampled** rewards to the weight
functions and **all K** rewards to the shift and MSE functions. Treat weights
as detached and **sum** the weighted target score vectors.

```python
import numpy as np
import video_verifier_kit as v

p = np.array([.48, .22, .13, .09, .05, .03])
r = np.array([.25, .75, .5, 1., .75, 0.])
pi = v.tilted_proposal(p, 1.5)
a, t = v.gumbel_topk_sample(pi, 4, np.random.default_rng(42))
b = v.optimal_wor_shift(p, r, 4, proposal_probs=pi)
ht = v.wor_ht_pg_weights(p, r[a], a, proposal_probs=pi, shift=b)
rb = v.gumbel_topk_rb_weights(p, r[a], a, t, proposal_probs=pi)
logit_gradient = rb @ (np.eye(len(p))[a] - p)
```

## Exact Plackett–Luce integration

For each subset T start with D(∅) = 1 and add
D(T) πᵢ / Σⱼ∉T πⱼ to D(T ∪ {i}) for every absent i. Sum final masses
containing i or containing both i and j to get qᵢ and qᵢⱼ respectively.
This positive recursion retains tiny tails even when the head rounds to one.
The lattice has up to 2ᴷ subsets and K·2ᴷ⁻¹ edges per state. The API caps K at 12.

Write sᵢ = ∇ log pᵢ, Iᵢ = 1[i selected]. With a full-support proposal,
E[Iᵢ/qᵢ] = 1. Thus Σᵢ Iᵢ pᵢ (rᵢ − b) sᵢ / qᵢ is unbiased for any
group-independent b since Σᵢ pᵢ sᵢ = 0. Use deterministic rewards here.
For Mᵢⱼ = pᵢ pⱼ ⟨sᵢ,sⱼ⟩ (qᵢⱼ/(qᵢ qⱼ) − 1), the exact MSE is
(r − b1)ᵀ M (r − b1). Its minimum is at b = (1ᵀ M r)/(1ᵀ M 1)
when the denominator is positive. A flat objective uses zero. G = K gives
zero MSE. The default uses sᵢ = eᵢ − p. A parameter score Gram gives the
corresponding oracle. The logit optimum can lose to zero in parameter space.

## Ranked Gumbel threshold and the peer correction

Perturb log π independently by standard Gumbels. Keep the top G actions S
and the next key κ (−∞ for a census). The full sampler costs O(K + G log G)
and uses O(K) storage. An external exact sequence sampler can supply the
same ranks and threshold. Weighting reads only G selected entries of normalized
NumPy arrays, uses O(G) work and memory, and assumes full support and the same
key normalization used for sampling. The caller must check the full distribution
upstream. Use representable probabilities. Truncating the proposal to a beam
with missing target support changes the estimand.

**Condition on all keys except i.** Let tᵢ be the Gth largest other key.
Selection then has probability Qᵢ(tᵢ) = −expm1(−exp(log πᵢ − tᵢ)).
Whenever selected, tᵢ = κ. Consequently E[Iᵢ/Qᵢ(κ) | other keys] = 1,
which proves unbiasedness for fixed shifts. The shared κ alone does not
make indicators independent. They always sum to G.

For the default `loo_optimal`, define B(V) as a weighted mean over peers
with weights (pⱼ/πⱼ)(1 − pⱼ)², zero if the denominator vanishes.
This minimizes the peer weighted squared residual for the own-logit
derivative proxy. It does not guarantee minimum population variance.
Use Bᵢ = B(S excluding i) and B₀ = B(first G−1 ranked items). Return

    wᵢ = pᵢ [(rᵢ − Bᵢ)/Qᵢ(κ) + Bᵢ − B₀]    for selected i.

To prove the correction, define Cᵢ on every draw as B of the top G−1
other keys. It is fixed given those keys. When selected, Cᵢ = Bᵢ.
When absent, Cᵢ = B₀. Hence Iᵢ(Bᵢ − B₀) = Cᵢ − B₀ pathwise.
After expectation the two Cᵢ terms cancel, leaving pᵢ(rᵢ − E[B₀]).
Summing against scores removes the common baseline. Preserve rank order.
Dropping the correction multiplies the expected gradient by 4/3 for
uniform K = 4 and G = 2, since a peer then averages over three other actions.

For background see [Kool et al., ICLR 2020, Eq. 15](https://arxiv.org/abs/2002.06043).
Here the RB API uses their importance-weighted threshold construction with
a ranked correction derived above. Their unordered-set estimator further
integrates randomness and is a separate algorithm.

## When does it help?

In the six-action LoRA dev audit (192 states, G = 4), iid rolls covered
1.988 distinct actions on average. Weighted sparse full-parameter MSE was
7.079 for iid logit-shifted inclusion, 1.428 for logit-shifted WOR-HT and
3.126 for corrected Gumbel (4,096 draws per state). At G = 2 corrected
Gumbel rose to 51.58 versus 16.29 for iid. This comparison includes different
baselines. Both logit shifts require all rewards. Gumbel uses sampled rewards.

To isolate threshold noise, take uniform K = 50,000, balanced binary rewards,
G = 4 and a common shift of 1/2. Duplicate probability is only 0.012%.
Exact logit MSE is 0.062496 iid, 0.062494 marginal WOR and 0.083325 threshold.
Indeed Q(κ) is Beta(G+1,K−G), independent of uniform ranks. Its first two
inverse moments give threshold MSE (K−1)(K−G)/(4 K² (G−1)) for 1 < G < K.
At G = 1 the second moment can diverge. Small groups can also have heavy
tails, so finite Monte Carlo standard errors warrant caution.
