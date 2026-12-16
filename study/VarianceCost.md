# Stopped Pass@k: exact variance per rollout budget

**Result.** In the four-logit policy below, stopped pivotal PKPO reached twice the gradient precision per expected rollout budget in **5,694 / 129,486** valid design points. Of these, **3,208** stopped *before* the threshold guaranteeing an identical full-PKPO gradient. Raw stopped REINFORCE never reached 2x. A time-dependent predictable baseline can do substantially better than raw REINFORCE, but its results depend strongly on how it is calibrated. These are design points, not samples of real training prompts.

[Per-rate summary](../results/rlvr_variance_cost.summary.csv) | [Full compressed CSV](../results/rlvr_variance_cost.csv.gz) | [CPU calculation](variance_cost.py) | [Independent tests](../test_stopped.py)

## Protocol and denominator

No axis values were specified in the request. The grid uses $n\in\{8,16,32,64,128\}$, **every** $1\le k,r\le n$, and the six pass rates from the previous study: $.01,.05,.10,.25,.50,.80$. This is 130,944 distinct $(n,k,r,p)$ cells, or 261,888 rows for two score models. $p=0,1$ are excluded because the reference variance degenerates. The policy is fixed while estimating each cell; attempts are IID conditional on the prompt, with a policy-independent binary verifier.

$$\eta=\frac{V_{\rm stop}\,E[T]}{V_{\rm PKPO}\,n}.$$

Here $T$ is the exact hit time or cap. $V$ is the scalar variance or the trace of the vector covariance; the reference is the **fixed-$n$ binary PKPO leave-one-out gradient** from [equation 33](https://arxiv.org/html/2505.15201v5#S4.SS3), not a full-budget REINFORCE estimator. $\eta<1$ is better; $\eta\le1/2$ and $\eta\le1/3$ mean at least 2x and 3x lower expected rollout work for the same gradient mean-squared error across independent groups. Equivalently, fix the number of groups and compare variance times expected cost. This is not a finite-budget adaptive packing rule or a training-quality guarantee.

Two score laws with exactly the same pass rates are tested. The scalar Bernoulli-logit score is $Y-p$. For the four-logit softmax, the probabilities of the two passing and two failing actions are $(3p/4,p/4,(1-p)/2,(1-p)/2)$; the score is the action's one-hot vector minus this probability vector. Scores **vary within a grade**. Neither law is presented as an LLM score distribution.

## Predictable and Rao-Blackwellized estimators

Let $Z$ be the corrected stopped reward, $S_i$ the entire completion score, $q=1-p$, and $H_i$ the indicator that $i\le k$ and no earlier grade was a hit. For any fixed $a$, $C(a)=\sum_{i\le\min(T,k)} H_i a^{k-i+1} S_i$ has mean zero: both reaching step $i$ and its coefficient are known before sampling $i$. Thus the raw gradient $R=(Z-1)\sum_{i\le T}S_i$ admits the per-step baseline $b_i=1-\alpha H_i a^{k-i+1}$ (take $b_i=1$ after $k$). Stop-gradient through all coefficients. The current grade and the eventual value of $T$ are **not** inputs to the baseline.

Write a bar for conditional expectation over the orders consistent with the hit/cap state **and the unordered stopped completions**. This changes per-completion weights, not the sampled score vectors. In particular it retains noise among different correct answers. The grid compares:

| CSV method | Gradient |
|---|---|
| `raw` | $R$, using $b_i=1$ |
| `predictable_rb` | $R+\bar C(1)$: simple grade-history baseline, no $p$ |
| `oracle_gate_rb` | $R+\alpha\bar C(1)$, best scalar coefficient at the true $p$ |
| `oracle_value_rb` | $R+\alpha\bar C(q)$, best coefficient for the time-dependent gate at the true $p$ |
| `frozen_value_rb` | Same time-dependent gate, but **both** $a=3/4$ and $\alpha$ come from the reference policy at $p_0=1/4$. Stored by $(n,k,r,\text{score model})$; no test-group data or test $p$ |
| `failure_rb` | $\bar K_-$, where $K_-=-\mathbf1[\text{first }k\text{ all fail}]\sum_{i\le k}S_i$ |
| `pivotal_rb` | $\bar K_+$, where $K_+$ is the unique passing completion's score in the first $k$, or zero |
| `half_mix_rb` | $(\bar K_++\bar K_-)/2$, no tuning |
| `oracle_failure_value_rb` | $\bar K_-+\lambda\bar C(q)$ with the grade-history optimal baseline for the **ordered** $K_-$, then condition over order |

The two elementary kernels have mean $kq^{k-1}\nabla p$. $K_-$ is already zero on a hit before $k$; $K_+$ is not determined by **one** early hit. Thus pivotal and half-mix entries are blank for sequential $r=1,k>1$; the other methods cover these cells. The fitted coefficient is $-E[R\cdot\bar C]/E[\|\bar C\|^2]$. It minimizes trace variance **only for its specified control**, not over all predictable baselines or gate shapes. The frozen control need not be dominated by a different-shaped oracle. Fitting on the same stopped group would invalidate the zero-bias argument.

For the failure-kernel oracle, write $M=\|E[S\mid 1]-E[S\mid 0]\|^2$ and $v_y=\operatorname{tr}\operatorname{Cov}(S\mid Y=y)$. Conditional on a still hit-free prefix, the probability of the all-failure event is $q^{k-i+1}$ and $E[-K_-\cdot S_i\mid\text{all failures}]=k p^2 M+v_0$. Score increments with predictable coefficients are orthogonal across steps. Projecting on each reached grade history gives $\lambda=(kp^2 M+v_0)/(pqM+pv_1+qv_0)$. On a Bernoulli logit this makes the gradient identically $kpq^k$ and its variance exactly **zero**. That is a diagnostic of an oracle with known $p$, not a usable noise-free policy gradient.

## Exact computation

A hit at time $t$ has $O=\binom{t-1}{r-1}$ compatible grade orders, even at the cap; a cap miss with $h<r$ hits has $O=\binom nh$. Weight each state by $O p^h q^{t-h}$. Let $F_j$ count its compatible orders with no hit in the first $j$ positions, with $F_0=O$ and $F_j=0$ beyond an early hit. For $C(a)$ the unnormalized total hit and miss credits at $j$ are $a^{k-j+1}(F_{j-1}-F_j)$ and $a^{k-j+1}F_j$. Sum, divide by $O$, and share each grade's total equally among its completions. This implements the predictable baseline **before** conditioning; naively using the final hit count as a baseline would not.

For conditional total credits $x,y$ on $h$ successes and $m$ misses, the exact variance is

$$ E\left[M(qx-py-kpq^k)^2 + v_1 x^2/h + v_0 y^2/m\right], $$

where an absent grade contributes zero. The four-logit model has $(M,v_1,v_0)=(9/8,3/8,1/2)$; the scalar one has $(1,0,0)$. The program sums integer terminal masses and rational cross-moments, verifies the gradient mean and zero-mean controls in **every cell**, and checks the full-PKPO variance in the lossless regime. A separate test enumerates complete four-action trajectories and their score vectors, including Rao-Blackwell conditioning, to verify **all nine** ratios without this moment formula.

## Results

Four-logit trace variance, sequential $E[T]$ cost. The 3x column is included in the 2x column. Many strict improvements are arbitrarily close to ties; the threshold columns are more informative.

| Method | Valid cells | $\eta<1$ | At least 2x | At least 3x |
|---|---:|---:|---:|---:|
| Raw | 130,944 | 11 | 0 | 0 |
| Simple predictable + RB | 130,944 | 0 | 0 | 0 |
| Simple gate, oracle scale | 130,944 | 12 | 0 | 0 |
| Time gate, oracle rate and scale | 130,944 | 42,837 | 26,024 | 11,848 |
| Time gate, frozen at .25 | 130,944 | 27,258 | 7,541 | 1,368 |
| Failures only, RB | 130,944 | 259 | 0 | 0 |
| Pivotal success, RB | 129,486 | 112,820 | 5,694 | 2,487 |
| Fixed half mixture, RB | 129,486 | 1,978 | 518 | 6 |
| Failure kernel, time oracle + RB | 130,944 | 20,491 | 495 | 0 |

**Transfer matters.** Of the frozen time gate's 7,541 twofold gains, **7,207** occurred at its calibration rate. Across the other **109,120** cells, it reached 2x in **334** and 3x in **124**. It did not improve on full PKPO in *any* four-logit cell at $p=.5$ or $.8$. Even gains at $r=n$ are possible with a different estimator (55 twofold gains for the frozen gate): these are variance reduction with **no** rollout savings. Grid counts give equal weight to cells, not to prompts or training steps.

**Decision examples.** Each entry is $\eta$, not its reciprocal. The last column charges whole batches of four for the **same prefix weights**, ignoring overshoot: $\eta_{B=4}=\eta E[D_4]/E[T]$. It is not the previous study's estimator that makes use of the overshoot.

| $(n,k,r,p)$ | $E[T]$ | Raw | Pivotal RB | Time oracle | Time frozen | Pivotal, paid $B=4$ |
|---|---:|---:|---:|---:|---:|---:|
| (16,8,2,.25) | 7.706 | 8.318 | 1.692 | 2.964 | 2.964 | 1.988 |
| (16,16,2,.25) | 7.706 | 2.394 | .482 | .436 | .436 | .566 |
| (32,24,6,.50) | 12.000 | 4.757 | .380 | .303 | 603.173 | .427 |
| (128,61,12,.25) | 48.000 | 3.960 | .632 | .595 | .595 | .652 |
| (128,61,12,.50) | 24.000 | 356.239 | 73.953 | 32.453 | $1.01\times10^{11}$ | 78.575 |

At $(32,24,6,.50)$ the pivotal rule is **not** pathwise lossless (that would require ten hits), yet it saves **2.63x** expected work at equal trace precision, or **2.34x** with four-rollout billing. At $(16,8,2,.25)$ it generates fewer than half the rollouts but **loses** on equal precision. At the original pilot design the gradient is tiny on highly saturated prompts; a large variance *ratio* need not imply large absolute noise. The CSV includes reference variance and expected draws so absolute stopped variance is recoverable as $\eta\,nV_{\rm PKPO}/E[T]$.

**Recommendation.** Keep pivotal credit as the first stopped comparator. A calibrated history baseline is worth testing, but use an independent rollout history or cross-fitting, and measure gradient precision out of calibration. For LLM training, estimate conditional score moments on held-out on-policy prompts and bill tokens and whole batches. This grid establishes exact fixed-policy results, not a 2x guarantee for LLM updates, time to target quality, or GPU wall time.

## Reproduce

```sh
python -m unittest -v test_stopped.TestVarianceCost
python -m study.variance_cost
python -m study.variance_cost --cell 32 24 6 1/2
```

The final standard-library CPU sweep took 75 seconds on this machine. The grid stores numbers to 12 significant digits and exact threshold classifications (`3x+`, `2x+`, `win`, `tie`, `loss`, `NA`); a displayed `1` can be a rounded non-tie. `--cell` prints exact fractions. For a full rational serialization, run `python -m study.variance_cost --exact --output results/rlvr_variance_exact.csv.gz`. Custom finite grids use `--caps` and `--rates`.