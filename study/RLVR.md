# Can stopped rollouts train for Pass@k without gradient bias?

**Yes for the on-policy binary-verifier objective.** There are two different savings claims. Stopping at a chosen hit threshold can preserve the *mean* gradient while changing its variance. In a narrower regime it preserves the *actual full-budget PKPO gradient on every rollout bank*. Only the latter automatically buys fewer rollouts at identical updates. Neither is a measured LLM training-time speedup.

## From the stopped reward to a gradient

Fix a prompt, a cap $n$, $1\le k\le n$, a hit threshold $r$, and a batch width $B$. Draw independent completions from the same current policy. Write $Y_i$ for the binary verifier result, $p=\Pr(Y_i=1)$, and $S_i=\nabla_\theta\log\pi_\theta(A_i\mid x)$ for the **whole-completion** score. The target is $J_k=1-(1-p)^k$ and $\nabla J_k=k(1-p)^{k-1}\nabla p$. Average over the intended prompt distribution, not over the random number of completions.

Let $T$ be the exact threshold hit time or cap, and $D$ the number actually generated, including the last batch. The [existing corrected reward](../Theory.md) $Z$ depends only on the prefix through $T$, and $E_\theta Z=J_k$ for every policy in the model. The probability of a terminal prefix is the product of its policy probabilities times a parameter-independent indicator that the stopping rule accepts that prefix. Differentiating this likelihood gives

$$ G_{\rm prefix}=(Z-b)\sum_{i=1}^{T}S_i,\qquad E_\theta G_{\rm prefix}=\nabla_\theta J_k. $$

Here $b$ is detached and fixed before sampling the group: the stopped score has mean zero by differentiating total probability one. This requires the usual score-identity regularity (common support, integrable scores and interchange of derivative and expectation), a policy-independent verifier conditional on the answer, and a fixed attempt order, not completion-time order. In [stopped.py](../stopped.py), `record.prefix_advantages(k)` uses $b=1$ and assigns zeros to the paid overshoot. For a different scalar statistic that **uses** the overshoot, the direct likelihood score is the sum through $D$, not $T$. Unbiasedness for an archived finite-bank score alone is not a policy-gradient theorem.

## A stopped PKPO advantage

[Walder & Karkhanis, PKPO, equation 33](https://arxiv.org/html/2505.15201v5#S4.SS3) subtract the maximum reward of the other members of each subset. For binary outcomes, its first-$k$ kernel $K$ is the score of the **only success** if there is exactly one, and zero otherwise. Independence gives $E K=k(1-p)^{k-1}E[Y S]=\nabla J_k$. Averaging over all $k$-subsets of a fixed bank gives their full reference, with $C$ total hits:

$$ G_n=\frac{\binom{n-C}{k-1}}{\binom nk}\sum_{i:Y_i=1} S_i. $$

We instead average $K$ over the orders compatible with reaching the **observed** final batch. Let $u$ be the number paid before that batch, $v=D-u$ its actual width, and $c$ the hits among all $D$ paid completions. Given the unordered paid completions and $D$, every ordering with fewer than $r$ hits in the first $u$ slots is equally likely. On a stop before the cap we also know $c\ge r$. Count the allowed hit placements by

$$ H(u,v;c,r)=\sum_{j=0}^{r-1}\binom uj\binom v{c-j}, $$

with impossible choices counted as zero. For $D\ge k$, put $a=\min(k,u)$ and $b=k-a$. The unique hit in the first $k$ can be in one of $a$ earlier slots (consuming a unit of the earlier hit budget), or in one of $b$ last-batch slots. By symmetry each of the $c$ observed successes is equally likely to be that hit. Its weight is therefore

$$ w=\frac{a H(u-a,v-b;c-1,r-1)+b H(u-a,v-b;c-1,r)}{c H(u,v;c,r)},\qquad G_{\rm stop}=w\sum_{i\le D:Y_i=1} S_i. $$

Return zero when $c=0$. If $D<k$, the kernel is already zero provided at least two successes have been seen. The API therefore requires $r\ge2$ or $B\ge k$ for this estimator; the prefix method has no such restriction. Misses at the cap, hits at the cap, and a short final batch are included. In particular, treating the paid prefix as a new fixed-size bank is **not** this conditional expectation.

This is Rao-Blackwellization of a **vector gradient**: $G_{\rm stop}=E[K\mid D,\text{unordered paid completions}]$. Its expectation is the target gradient. Moreover, conditional on the unordered **full** bank, the same count averages $K$ over permissible paid-prefix orders, independently of the unseen suffix's identities. Averaging over the possible paid sets thus gives $E[G_{\rm stop}\mid\text{unordered full bank}]=G_n$. Total covariance sandwiches the stopped covariance between that of $G_n$ and that of $K$ (in positive-semidefinite order). It need not beat $G_n$ after accounting for cost.

**Lossless threshold.** For $k\ge2$, once $n-k+2$ successes have occurred, even filling the suffix entirely with failures leaves fewer than $k-1$ failures. Every full PKPO weight is already zero. If the threshold is missed, all $n$ are observed and the ordering constraint is vacuous. Thus using $r=\min(n,n-k+2)$ gives exactly $G_n$ for every possible ordered bank, not just in expectation. At $n=k$ stop at the **second** success. A single success can still carry the entire update. At $k=1$ the lossless reference uses the full bank. This is a consequence of binary PKPO, not a claim to have invented its fixed-budget gradient. [Reinforce-Ada](https://arxiv.org/abs/2510.04996) motivates adaptive allocation for nonlinear objectives; we do not reproduce its optimizer or claim to outperform it.

## CPU evidence

**Full variance-cost diagnostic:** [exact grid and predictable-baseline comparisons](VarianceCost.md). This follow-up compares nine estimators against fixed-budget PKPO at every $k,r$ for five caps and six pass rates. It distinguishes baseline calibration from transfer and exact hit time from paid batch cost.

**Exact checks.** [Tests](../test_stopped.py) enumerate binary paths through cap six, check the per-success conditional probabilities and pathwise equality, and enumerate multi-action softmax policies whose scores differ even within one grade. All gradient coordinates match the analytic derivative as rational numbers. Negative control: for a Bernoulli logit with $p=2/5$, $(n,k,r,B)=(4,2,2,1)$, the correct gradient is $36/125$. Using the fixed-bank PKPO formula at the random paid length gives $156/625$. Multiplying the prefix gradient ($b=1/3$) by $n/D$ gives $844/1875$. Neither discrepancy is Monte Carlo noise.

**Cost versus noise.** The [moment table](../results/rlvr_moments.csv) sums terminal probabilities exactly for four softmax logits. Given a hit the two valid actions have probabilities $(3/4,1/4)$; given a miss the other two have probabilities $(1/2,1/2)$. No sampling or surrogate scores from an LLM are used. The equal-precision work factor is $n\,\mathrm{tr}\,\mathrm{Cov}(G_n)/(E[D]\,\mathrm{tr}\,\mathrm{Cov}(G_{\rm stop}))$: above one is better for averaging independent groups at a fixed policy and prompt. This is not time-to-quality during training.

| $(n,k,r,B)$ | $p$ | Full / stopped rollouts | Stopped / full variance | Equal-precision work factor |
|---|---:|---:|---:|---:|
| (16,8,2,2) | .05 | 1.06x | 1.25x | 0.85x |
| (16,8,2,2) | .25 | 1.96x | 3.45x | 0.57x |
| (16,8,2,2) | .50 | 3.60x | 7.11x | 0.51x |
| (128,61,12,4), original pilot threshold | .25 | 2.59x | 1.67x | 1.55x |

**Training, not just a frozen-policy test.** [CPU study](rlvr.py): a two-token autoregressive policy with a routing logit and two conditional answer logits per prompt. A parity verifier accepts two of four trajectories. Six equally weighted prompt contexts span easy and hard starting pass rates. The policy changes after each fixed six-prompt update; its objective is evaluated exactly on those six contexts, not on held-out language tasks. No backend or model downloads are required. The table gives means over 24 paired seeds; a rollout factor divides total full by total stopped draws. Separate per-update/per-prompt RNG streams allow pathwise comparison without drawing any skipped suffix in the stopped arm.

| Target | Method (cap 16 unless noted) | Rollouts at 96 updates | Pass@k at 96 updates | Pass@k at budget 9,216 |
|---|---|---:|---:|---:|
| 16 | Full PKPO | 9,216 | .9883 | .9883 |
| 16 | Two-hit PKPO | 4,722 | .9883 | .9972 |
| 8 | Full PKPO | 9,216 | .9647 | .9647 |
| 8 | Two-hit PKPO | 4,409 | .9616 | .9959 |
| 8 | Lossless ten-hit PKPO | 8,993 | .9647 | .9667 |
| 8 | Lossless two-hit PKPO, cap 8 | 3,249 | .9600 | .9970 |

At Pass@16, all parameters matched at **every** paired update: 1.95x fewer training rollouts, not a demonstrated 3x. At Pass@8 the two-hit rule used 2.09x fewer, but did not reproduce the full update. The cheaper cap-eight competitor also performed well. At the common budget the two-hit minus full objective difference was +0.90 and +3.12 percentage points at Pass@16 and Pass@8 respectively (paired descriptive two-standard-error widths 0.09 and 0.53 points). Each arm starts a complete update only if the maximum 96 draws remain; fewer than 96 budgeted draws can go unused. [Raw per-seed outcomes and nonzero-group counts](../results/rlvr_training.csv).

**Actual checkpoint archives, cost only.** Project a uniformly sampled group of 16 from each recorded bank, without replacement, then pay the full last batch. Under the lossless two-hit design ($k=16,B=2$), the following are ratios of expected total costs; they are not wall-clock measurements:

| Checkpoint / panel | Full / stopped rollouts | Full / stopped output tokens |
|---|---:|---:|
| Distill | 2.58x | unavailable |
| DeepScaleR | 2.87x | unavailable |
| Qwen2.5-0.5B-Instruct | 1.29x | 1.23x |
| Qwen2.5-Math-1.5B-Instruct | 2.72x | 2.34x |
| Qwen2.5-Math-7B-Instruct | 3.43x | 2.63x |
| Pythia-12B / MATH | 1.03x | unavailable |

The [complete archive grid](../results/rlvr_archive.csv) includes all 13 panels and batch widths 1, 2, 4, 8 and 16 for the 16-rollout design. It integrates the hypergeometric subbank hit count, then the inclusion probability of each successful or failed answer, retaining the observed association of grade with length. No invented logits or gradients are attributed to these models. At $k=8$ the **lossless** 16-rollout reference saves just 1.21x and 1.28x on Distill and DeepScaleR at $B=2$. An all-fail prompt or launching all $n$ at once saves nothing.

## Using the estimator

`evaluate_pkpo(draw_batch, n, k, r, batch_size)` returns `(record, hit_weight)`; the callback must retain the actual completions and binary grades it generated. For one prompt, recompute their sequence log probabilities under the **unchanged sampling policy**, including its sampling temperature. With aligned tensors for all `record.generated` paid attempts, the loss for gradient descent is:

```python
record, weight = evaluate_pkpo(draw_batch, n=16, k=16, r=2, batch_size=2)
group_loss = -float(weight) * (binary_grades * sequence_log_probs).sum()
```

Sum sampled-token log probabilities per response, then **sum** the weighted responses per prompt and average over the fixed prompt batch, including zero-update prompts. Treat grades, weights and baselines as detached. Do not divide by paid responses, token lengths or the number of successes; do not standardize advantages using the stopped group. The theorem is for the raw on-policy gradient, not PPO clipping, stale rollouts, extra KL/entropy losses, best-of-$n$ filtering, or outcome-dependent dropping of prompts. Those terms need their own accounting. Realized optimizer trajectories are guaranteed identical only in the pathwise regime with matched randomness and no additional losses depending on skipped samples.

```sh
python -m unittest -v test_stopped.TestPolicyGradient
python -m study.rlvr
```

**Decision.** For binary Pass@16 with 16 planned rollouts, try the lossless two-hit rule first. For $k<n$, compare the stopped rule with both fixed-$n$ PKPO and lossless cap-$k$ PKPO at matched tokens or target quality. A next CPU-only test is a frozen small language model with an on-policy trainable head on held-out verifiable prompts: log per-prompt projected score gradients, charged output tokens, and nonzero-update rates by difficulty. Archive replay cannot establish LLM learning curves, wall time, verifier overhead, or accelerator utilization.