# Estimating an entire pass@k curve from stopped trials

## Target and assumptions

Take one fixed problem, a binary verifier, and a planned cap of $n$ attempts. For $1\le k\le n$, pass@k asks whether at least one of $k$ attempts succeeds. If the full bank contains $C$ successful answers, the standard combinatorial estimate is

$$
U_k(C)=1-q_n(C,k),\quad q_n(c,k)=\frac{\binom{n-c}{k}}{\binom nk}.
$$

An impossible choice has binomial coefficient zero. Consider a uniformly random order of this fixed bank. All expectation and concentration statements below are conditional on the fixed counts. They also apply to fresh, exchangeable binary outcomes conditional on their total. With independent identically distributed attempts of success probability $p$, the unconditional estimand is $1-(1-p)^k$. There is no assumption about how difficulty varies across prompts. Randomly replaying old counts does not test whether live sampling is exchangeable.

## Estimator

Fix $1\le r\le n$ before generating a prompt's answers. Stop at the $r$th success or after $n$ trials. Let $T$ be the number of attempts observed.

- If the cap is reached with fewer than $r$ successes, return the standard full-bank curve.
- If the $r$th success occurs at time $T$, including a hit at the cap, return

$$
G_k(T)=\begin{cases}
1-\dfrac{\binom{T-r}{k}}{\binom{T-1}{k}}, & k<T,\\
1,& k\ge T.
\end{cases}
$$

The last observation is a guaranteed success when the threshold is reached. For $k<T$ the exchangeable part consists of the previous $T-1$ positions with $r-1$ hits. For instance, stopping at success 12 on attempt 20 gives the corrected pass@1 estimate $11/19$ instead of the naive $12/20$.

## Conditional unbiasedness and minimum variance

The event of a hit among the first $k$ trials has conditional mean $U_k(C)$ given the total $C$. Given $T$ and that the threshold was hit, the first $T-1$ positions contain a uniformly located set of $r-1$ hits, even after conditioning on $C$. Given that the threshold was missed, the entire bank is observed and uniformly ordered conditional on $C$. Averaging the event indicator over these arrangements gives exactly $G$. The tower property proves $\mathbb E[G_k\mid C]=U_k(C)$ for every $C,k$. All $k$ use one transcript.

For a fixed cap and threshold, label the terminal state by its count $0,\ldots,r-1$ on a miss or its hitting time $r,\ldots,n$ on a hit. Conditional on that state, the observed binary path has a distribution independent of $C$. Thus averaging any unbiased estimator over those paths removes dependence on their precise order and weakly lowers variance. Let $P$ map terminal scores to means conditional on $C$. The first $r$ rows form an identity block. For $c\ge r$ and $r\le t\le n$,

$$
P_{ct}=\frac{\binom{t-1}{r-1}\binom{n-t}{c-r}}{\binom nc}.
$$

The lower block becomes triangular after reversing its rows, with positive diagonal. Therefore $PG=U$ has a unique solution. This gives minimum variance for each $k$ among all conditionally unbiased, single-prompt binary-path estimators **under this fixed stopping design**. It also holds for fixed linear combinations of the curve. The argument is a specialization of classical sequential unbiased estimation. It gives no optimality over arbitrary sampling policies, biased rules or estimators with side information.

### Connection to classical sequential estimation

At a finite cap, unbiasedness under every Bernoulli probability and conditional unbiasedness at every count are equivalent for rules whose design and scoring do not use the unknown probability. To see the converse, extend a stopped IID experiment to $n$ draws without revealing the suffix. Put $d_c=\mathbb E[G_k\mid C=c]-U_k(c)$. These numbers are independent of $p$ because the ordering given $C$ is uniform. Unbiasedness for $1-(1-p)^k$ implies

$$
\sum_{c=0}^n \binom nc d_c\,p^c(1-p)^{n-c}=0
\quad\text{for every } 0<p<1.
$$

Divide by $(1-p)^n$. A polynomial in $p/(1-p)$ vanishing for all positive arguments has all coefficients zero. Hence $d_c=0$ for each $c$. This connects the estimator to [classical sequential binomial theory](https://doi.org/10.1214/aoms/1177706361). The pathwise accuracy and work bounds below require separate arguments.

## A deterministic certificate against the full run

Pick a smallest reporting budget $L$. On a hit $C\ge r$, so the full-bank failure score is at most $q_n(r,L)$ for every $k\ge L$. The stopped failure score is at most $q_{n-1}(r-1,L)$ because $T\le n$ and, for fixed numbers of successes and draws, adding failures increases the chance of a miss. The second bound is the larger one. On a miss the answers agree. Hence, for $L<n$,

$$
\sup_{L\le k\le n}|G_k-U_k|
\ \le\ \epsilon_{n,r,L}=\frac{\binom{n-r}{L}}{\binom{n-1}{L}}.
$$

This holds for every ordering, without exchangeability. At $k=n$ the two values always coincide. The bound carries through any nonnegative weighted average with weights summing to one, and doubles for a comparison of two models. This is a bound on the discrepancy from the planned finite evaluation. It does not bound the distance to the population success probability, correct verifier mistakes, or establish statistical significance.

At $n=128,r=12,L=61$, the two-model bound is $2\binom{116}{61}/\binom{127}{61}\approx 0.00096576424$ in probability units, under 0.097 percentage points. It controls 68 budgets simultaneously. The smallest absolute published-data gap in that range is over 1.23 percentage points. The sign of every one of these point estimates is therefore preserved. We do not claim to reproduce a simultaneous significance test, its confidence limits, or the precise budget at which the curves cross.

## Sharp error bounds

The simple bound allows the two sides to err in either direction by the same amount. The attainable errors are asymmetric. Write $f_t(k)=q_{t-1}(r-1,k)$, taking $f_t(k)=0$ for $k\ge t$. At a hit time $t$, the feasible totals are exactly $r\le C\le r+n-t$. Thus the stopped score minus the full score is $q_n(C,k)-f_t(k)$, decreasing in $C$. On a miss the difference is zero. For each $k$ the exact overestimate and underestimate magnitudes are

$$
A_k=q_n(r,k),\qquad
B_k=\max_{r\le t\le n}\{f_t(k)-q_n(r+n-t,k)\}.
$$

The overestimate is attained by $r$ initial hits followed by failures. For an underestimate, choose the maximizing $t$ and make every suffix position a hit. Both extrema are nonnegative since $t=r$ permits $C=n$. A weighted mean with nonnegative normalized weights has errors in $[-B_k,A_k]$. A gap between two such means has absolute error at most $A_k+B_k$. Replicating the two witness paths across the respective sides attains it. Taking the maximum over the requested grid is therefore sharp, without any claim that the same ordering maximizes each coordinate.

For $n=128,r=12$ the largest sum over $k=61,\ldots,128$ occurs at 61. The witnesses are $(t,C)=(12,12)$ and $(126,14)$. They give $A_{61}=0.025275861$ and $B_{61}=0.034473940$ percentage points, hence **0.059749802 points** rounded upward for the paired guarantee. At every $k>n-r$ the score is exact since a threshold hit leaves at most $n-r$ failures. With 11 hits the worst single-item error is 0.07342 points. Twelve is the smallest fixed hit threshold meeting 0.05 points on this grid.

### When full counts are available for a retrospective check

Given $C=c\ge r$, the earliest and latest possible hits are $r$ and $n-c+r$. The minimum stopped score is $1-f_{n-c+r}(k)$ and the maximum is 1, since adding failures increases $f_t(k)$. When $c<r$, both endpoints equal $U_k(c)$. Average the endpoints separately for each side. The smallest possible gap is the right minimum minus the left maximum, and conversely for the largest. Each endpoint is attainable, even simultaneously across $k$, by ordering hits first or last independently for the two sides.

For the archived totals, the maximum paired discrepancy over the 68 budgets is **0.001662697 percentage points** rounded upward. The maximum possible stopped gap at $k=29$ is positive (+0.05458 points), although the full gap is negative. At $k=30$ it is already negative (-0.03804 points), and stays negative through 128. This wider range is a post hoc observation about these counts.

In a new evaluation we instead know the number $j$ of verified successes in $t$ observations, including any paid overshoot. The exact possible full-score interval is $[U_k(j),U_k(j+n-t)]$. The same endpoint subtraction bounds the full gap using only the observed data. The corrected point estimate can lie outside this interval, especially after a hit at the cap. Clipping it to the interval can destroy unbiasedness.

## How many draws are necessary?

Consider any rule operating on a single binary prefix, possibly with independent randomization. It must give per-question scores within $e$ of the full score at **every** $k\ge L$ for every completion and every realization of its randomization. It knows neither the hidden total nor any side information about the suffix. We compare expected draws under a uniform ordering conditional on each possible total. The bounds below do not constrain methods that promise only aggregate accuracy or allow a positive chance of breaking the tolerance.

### Exact optimum if bias is allowed

Imagine the entire path is drawn before the procedure starts. Let $X_t$ be the successes in its first $t$ positions even if sampling stopped earlier. At $X_t=j$, define

$$
W_{tj}=\max_{L\le k\le n}\bigl(q_n(j,k)-q_n(j+n-t,k)\bigr).
$$

If $W_{tj}>2e$, no output can cover both extreme completions. Nor could the procedure have stopped earlier, since possible completions only shrink along the path. Conversely, as soon as $W_{tj}\le 2e$, returning the midpoint of each possible score interval works. This is a pathwise fastest rule for deterministic accuracy alone. Its scores need not be unbiased.

For $n=128,L=61,e=1/2000$, the width test first permits stopping at 11 successes, at 10 successes with at most three draws left, or at the cap. This follows by checking the finite grid, including all $k$, with binomial coefficients. The expected cost of this midpoint rule across both archived panels is 86,517.83 draws.

### A stronger lower bound for bounded unbiased estimators

Suppose also that the score at $L$ is at most 1 and conditionally unbiased for **every** total $c$. Write $S$ for the stopping time and $F=1-\widehat U_L\ge 0$ for the reported failure score. Define

$$
p_{tj}(c)=\Pr_c(X_t=j)=
\frac{\binom tj\binom{n-t}{c-j}}{\binom nc},\quad
a_{tj}=\Pr_c(S\le t\mid X_t=j).
$$

For any feasible $c$, the first $t$ positions conditional on $X_t=j$ are uniform among strings with $j$ hits. As the rule is nonanticipating, **the same** $a_{tj}$ must work for all $c$ in $[j,j+n-t]$.

On $\{S\le t,X_t=j\}$ we could complete the length-$t$ prefix with only failures. Its total would be $j$ and the rule would return the same answer. Accuracy therefore forces $F\ge\delta_j=q_n(j,L)-e$. If $\delta_j>0$, nonnegativity elsewhere and unbiasedness give, for every feasible $c$,

$$
q_n(c,L)=\mathbb E_c F \ \ge\ \delta_j\,p_{tj}(c)\,a_{tj}.
$$

Let $b_{tj}=0$ if $W_{tj}>2e$. Otherwise take $b_{tj}=1$ if $\delta_j\le0$, and in the remaining cases take

$$
b_{tj}=\min\left(1,\min_{j\le c\le j+n-t}
\frac{\binom{n-L}c}{\delta_j\binom tj\binom{n-t}{c-j}}\right).
$$

We used $\binom nc q_n(c,L)=\binom{n-L}c$. Since $a_{tj}\le b_{tj}$, the tail sum gives a computable lower bound for each actual total $C$,

$$
\mathbb E_C S \ \ge\
\sum_{t=0}^{n-1}\sum_{j=0}^t p_{tj}(C)(1-b_{tj}).
$$

The midpoint optimum follows from the same sum by using only the width test. The stronger bound need not be attainable, because the fractions allowed at different times can constrain one another. It applies to any estimator in $[0,1]$ that meets these conditions, including the proposed full curve. It does not cover arbitrary scores exceeding 1.

For a uniform subset, symmetry of the $C+1$ failure gaps gives $\mathbb E_C T_r=(n+1)r/(C+1)$ when $C\ge r$, and the cap $n$ otherwise. Comparing with the two sums yields the following results. The archive ratios divide total expected draws by the sum of per-question lower bounds.

| Accuracy of 0.05 percentage points for each question | Lower bound on archived draws | Excess of 12-hit rule on archive | Largest ratio over individual totals |
|---|---:|---:|---:|
| Deterministic accuracy alone | 86,517.83 | 3.36545% | 1.091215 at 12 hits |
| Also bounded and unbiased at 61 | 89,117.72 | at most 0.34990% | at most 1.084834 at 11 hits |

The 0.35% result depends on this archive's mix of counts. It is neither a universal ratio nor an empirical comparison against every algorithm. The calculation uses the same tolerance for both designs. See [per-count costs](results/cost_bounds.csv) and [independent checks](test_stopped.py).

## Probability of exceeding one third of the original generations

Let $D$ be the sum of charged draws with batch size 1. Assuming independent random permutations across the 2,120 banks, for fixed counts $c_i$ and any $z>1$,

$$
\Pr(D\ge d)\le z^{-d}\prod_i\mathbb E_{c_i} z^{T_r}.
$$

Use the terminal probabilities above, assigning $T_r=n$ to misses. With $z=26/25$ and $d=90{,}454$, the first integer above one third of 271,360, the bound is below $1.55\times10^{-9}$. The calculation multiplies integer numerators and denominators, then rounds up on a grid of $10^{-20}$. No independence is needed for the **mean** 89,429.55 or the deterministic score guarantees. This probability is conditional on the archived counts and refers only to the number of draws.

## Output-token accounting

On a panel with recorded lengths, shuffle graded answers together with their lengths. For one tagged answer with $h$ successes among the other $n-1$ positions, its chance of being used in sequential sampling is $\min(1,r/(h+1))$. Its rank among those $h$ successes and itself is uniform. Thus for $c\ge r$ the expected token charge is

$$
\frac{r}{c}D_{\rm hit}+\frac{r}{c+1}D_{\rm miss},
$$

where $D_{\rm hit}$ and $D_{\rm miss}$ sum all output lengths by grade. If $c<r$ everything is charged. This allows arbitrary dependence between length and success. For batches, condition on the block containing the tagged answer. If the block begins after $s$ draws and has size $b$, its contribution to inclusion probability is $(b/n)\Pr(X_s<r)$, with $X_s$ drawn from the other $n-1$ positions with $h$ hits. Sum over blocks, truncating the last one at $n$. The stored lengths cover only the three Qwen panels.

## Error control at smaller budgets

For $m$ paired tasks, assume independent permutations across tasks and model sides. Let $u_c=U_k(c)$ and $g_j$ be the score in terminal state $j$. For any $\lambda\ge0$, compute $M_\pm(\lambda)=\max_c\sum_j P_{cj}\exp(\pm\lambda(g_j-u_c))$. If $D_k$ is the error in the estimated difference of mean scores,

$$
\Pr(|D_k|\ge d)\le 2\exp\left(m\left[\log M_+(\lambda)+\log M_-(\lambda)-\lambda d\right]\right).
$$

This follows from independence and Markov's inequality in each direction. Minimize separately for each $k$ and sum over the grid, using a zero tail probability if the exact support is strictly inside $(-d,d)$. The supplied numerical calculation at $d=0.015$, $m=1060$, $n=128$, $r=12$ yields an upper bound of about 0.0177 on the probability of any error exceeding 1.5 percentage points across all 128 budgets. This part uses floating-point evaluation. The high-budget certificate above uses integer arithmetic and has no random-order requirement.

## Why the control matters

Stopping after one success already gives an unbiased first-hit indicator for every $k$, and exactly scores the cap. Saturation alone also gives a cheap high-budget approximation. The research question is whether we can simultaneously lower variance at small and intermediate budgets, keep unbiasedness at every budget, and bound the largest possible deviation in the high-budget range with close to the minimum number of calls required for that guarantee. Both sequential binomial sampling and the first-success shortcut have substantial precedent.
