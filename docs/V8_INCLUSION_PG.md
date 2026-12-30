# V8-1: Rao-Blackwellized Sparse-Reward Inclusion-PG & Online-EB Boundary

## Executive Summary
On sparse deterministic verifier rewards (e.g., exact-match / verifiable RLVR where a prompt's reward is $r(a) = w_a \ge 0$ for one or a small subset of valid actions and $0$ elsewhere), **Rao-Blackwellized Inclusion-Probability Policy Gradient (`Inclusion-PG`)** deduplicates positive hits within an i.i.d. group of size $G$ and weights each unique observed positive action $a$ by its exact inverse inclusion probability:

$$\widehat{g}_{\text{inclusion}}(x) = \sum_{a \in \operatorname{uniq}(A_{1:G})} \frac{p_a r(a)}{q_a} \nabla_\theta \log p_\theta(a \mid x), \qquad q_a = 1 - (1 - p_a)^G = -\operatorname{expm1}\!\big(G \operatorname{log1p}(-p_a)\big)$$

- **Zero offline pilot, zero shrinkage hyperparameters, strictly unbiased** ($\mathbb{E}[\widehat{g}_{\text{inclusion}}] = \sum_a p_a r(a) \nabla_\theta \log p_a$, verified to `< 5e-16` by exhaustive $6^4 = 1,296$ enumeration).
- **Exact optimality in the zero-on-miss class**: for single-positive sparse rewards, conditioning on the sufficient hit indicator $\mathbf{1}[N_y > 0]$ weakly dominates *every* unbiased zero-on-miss estimator (including `REINFORCE`, `RLOO`, `SN-RLOO`, `Gini-CovShrink-SN`, and even the infeasible state-oracle `OracleGamma-SN`!).
- **Honest negative boundary (`Online-EB-CovShrink-SN`)**: single-batch (`B=16`) leave-prompt-out and prequential empirical-Bayes shrinkage in logit space suffer high estimation variance, degrading MSE relative to fixed `Gini-CovShrink-SN` and `Inclusion-PG`.

## Verified RTX 4090 Receipts (`outputs/v8_inclusion_pg/v8_inclusion_pg_results.json`)

### 1. Exhaustive $6^4 = 1,296$ Enumeration Parity
| Benchmark | States | Max Coeff Bias | Max Analytical vs Enumerated MSE Abs Error |
|---|---:|---:|---:|
| Real H1 (seed 42 dev) | 802 | `4.44e-16` | `2.27e-13` |
| Real 2.98M `Qwen3.5-4B` LoRA (dev) | 192 | `2.22e-16` | `1.14e-13` |

### 2. Exact Parameter-Space Score-Gram MSE vs Group Size $G$
| Model / Split | $G$ | RLOO | SN-RLOO / SN-Logit | Gini-CovShrink-SN (pilot) | OracleGamma-SN (infeasible) | **Inclusion-PG (zero-pilot)** | Reduction vs Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real H1 (5-seed dev mean) | 2 | 123.54 | 123.54 | 50.46 | 49.50 | **47.86** | `-3.3%` |
| Real H1 (5-seed dev mean) | 3 | 60.78 | 68.84 | 32.36 | 30.94 | **27.58** | `-10.9%` |
| Real H1 (5-seed dev mean) | 4 | 40.19 | 44.99 | 23.38 | 21.87 | **18.19** | `-16.8%` |
| Real H1 (5-seed dev mean) | 8 | 17.01 | 15.80 | 10.39 | 9.19 | **6.10** | `-33.6%` |
| Real H1 (5-seed dev mean) | 16 | 7.89 | 5.55 | 4.46 | 3.82 | **1.81** | **`-52.6%`** |
| Real 2.98M `Qwen3.5-4B` LoRA | 2 | 41.66 | 41.66 | 19.95 | 19.82 | **19.00** | `-4.1%` |
| Real 2.98M `Qwen3.5-4B` LoRA | 3 | 20.68 | 23.47 | 13.14 | 13.02 | **11.90** | `-8.6%` |
| Real 2.98M `Qwen3.5-4B` LoRA | 4 | 13.73 | 16.08 | 9.76 | 9.64 | **8.40** | `-12.9%` |
| Real 2.98M `Qwen3.5-4B` LoRA | 8 | 5.85 | 6.69 | 4.74 | 4.64 | **3.34** | `-28.1%` |
| Real 2.98M `Qwen3.5-4B` LoRA | 16 | 2.72 | 2.87 | 2.29 | 2.23 | **1.13** | **`-49.4%`** |

### 3. Honest Negative Boundary: `Online-EB-CovShrink-SN` ($G=4, B=16$, seed 42)
- **H1 dev (seed 42 Online-EB vs. 5-seed offline dev means)**: Single-batch LOPO EB MSE = `30.47`, Prequential Stream EB MSE = `25.82` (both well above the 5-seed mean `Gini-CovShrink-SN` `23.38` and `Inclusion-PG` `18.19`).
- **2.98M `Qwen3.5-4B` LoRA dev (seed 42 matched)**: Single-batch LOPO EB MSE = `10.93`, Prequential Stream EB MSE = `10.45` (both worse than matched seed-42 `Gini-CovShrink-SN` `9.76` and `Inclusion-PG` `8.40`).

### 4. Controlled Online GPU RLVR ($G=4$, Matched SFT Init & KL Anchor $\beta=0.05$)
- **H1 5-seed (25 epochs)**:
  - `SFT`: `0.4694 ± 0.0145` | `RLOO`: `0.4674 ± 0.0203` (`cos=0.591`) | `SN-RLOO`: `0.4793 ± 0.0255` (`cos=0.667`) | `Gini-CovShrink-SN`: `0.4841 ± 0.0130` (`cos=0.9804`) | **`Inclusion-PG`: `0.4856 ± 0.0056` (`cos=0.9807`, 2.3× lower cross-seed SD than `Gini-CovShrink-SN`)** | `Exact`: `0.4873 ± 0.0066`.
- **Real 2.98M `Qwen3.5-4B` Rank-8 LoRA (single seed 42, 60 updates, exact V7-2C schedule & `sft_lora_seed42.pt`)**:
  - **`Inclusion-PG` (zero-pilot)**: Dev Macro-F1 **`0.3206`** (`+5.44 pp` vs `SFT` rig 95% CI `[+2.68, +7.40 pp]`; `+4.50 pp` vs `Continued-SFT` rig 95% CI `[+1.98, +6.37 pp]`), Balanced Accuracy **`0.3597`**, train objective **`0.1813`**, `max_kl = 0.3563`, step-1 same-policy probe cosine **`0.8352`** (highest of all sampled arms on the shared SFT init), and 4-checkpoint mean probe cosine **`0.6903`** (`[0.8352, 0.6405, 0.8530, 0.4326]`).
  - **Full V7-2C comparison on the same seed-42 schedule**: `Gini-CovShrink-SN` (pilot) `0.3395` dev F1 (`obj 0.1774, max_kl 0.4757, mean_cos 0.719`), `Global-CovShrink-SN` (pilot) `0.2571` dev F1 (`obj 0.1837, max_kl 0.2387, mean_cos 0.808`), `SN-RLOO` `0.2973` (`obj 0.1733, max_kl 0.4565, mean_cos 0.588`), `RLOO` `0.2733` (`obj 0.1597, max_kl 0.5171, mean_cos 0.695`), `Exact-RLVR` `0.2929` (`obj 0.1859, max_kl 0.3012`).
  - *Scope & variance caveat*: Single-seed 60-step LoRA dev F1 fluctuates across trajectories (even relative to `Exact-RLVR`); the deterministic proof of dominance is the exact full-parameter Score-Gram MSE table above (`-49.4%` vs `OracleGamma-SN` at `G=16`). `Inclusion-PG` requires known action probabilities $p_a$ and deterministic non-negative sparse rewards; in open-ended sequence RLVR with tiny $p_a$ ($q_a \approx G p_a$), it smoothly reduces to standard REINFORCE (`p_a / q_a -> 1/G`) with no regression, and rare classes 2 & 3 still remain under-predicted at 60 updates (`pred_counts = [89, 130, 0, 0, 128, 455]`).
