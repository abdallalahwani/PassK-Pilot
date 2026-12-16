# Estimating pass@k with a third of the generations

On the archived DeepScaleR comparison, stopping each question at 12 verified successes or 128 attempts reduces expected generations by **67.04%**. Under uniform random ordering the corrected score is unbiased for the conventional full-bank score at every k from 1 to 128. For k = 61 through 128, the paired discrepancy is **less than 0.060 percentage points for any ordering**. The two guarantees have different assumptions.

[Four-page research note](output/pdf/stopped-pass-at-k.pdf) · [Mathematical proofs](Theory.md) · [Exact calculations](certify.py) · [Online evaluator](stopped.py)

## Repository guide

| Area | Files |
|---|---|
| Evaluation | [Estimator](stopped.py) · [Proofs](Theory.md) · [Reproduction instructions](#reproduce) |
| Pilot | [Data and licenses](data/) · [Source manifest](sources.json) · [Tables](results/) |
| Training | [Stopped gradients](study/RLVR.md) · [Variance and cost](study/VarianceCost.md) |
| Live experiments | [Study status](study/README.md) · [Protocol](study/protocol/live.json) · [Saved runs](study/results/live/) |

**Training extension** · [Unbiased stopped gradients for Pass@k RLVR](study/RLVR.md). For binary PKPO with 16 planned rollouts and target Pass@16, stopping at the second success reproduces the full policy-gradient update on every bank. The CPU study separates paired training results, variance at equal rollout cost, and cost-only projections on archived checkpoints. It does not measure LLM training speed.

## What was tested

The [public DeepScaleR evaluation](https://github.com/cafferychen777/passk-inference/tree/main/examples/deepscaler32k) contains 1,060 matched math problems. DeepSeek-R1-Distill-Qwen-1.5B and DeepScaleR-1.5B-Preview each received 128 generations per question. The authors report a loss for the latter at budgets 61 through 128. That region informed our choice of stopping rule, making this a retrospective analysis. The archive supplies counts. Its original answer order and generated lengths are unavailable here.

| Measure | Result |
|---|---:|
| Conventional generated answers | 271,360 |
| Expected generations under random ordering | 89,429.55 |
| Expected savings, one attempt at a time | 67.04% |
| Expected savings, paying for blocks of 16 | 63.97% |
| Worst paired discrepancy for any banks and orders, k = 61–128 | < 0.059750 percentage points |
| Worst paired discrepancy at the archived counts, all orders, k = 61–128 | < 0.001663 percentage points |
| Full-run gap, DeepScaleR minus distilled model, k = 61–128 | −1.98 to −1.24 percentage points |
| Point-estimate directions preserved for every ordering in that range | 68 of 68 |
| Median / 95th percentile of the largest paired error over all 128 budgets, 1,000 replays | 0.188 / 0.483 percentage points |

The original simple bound of 0.09658 points remains valid. The [sharp bound](Theory.md#sharp-error-bounds) uses the largest possible overestimate on one side and underestimate on the other. The smaller archive-specific number uses the known totals to restrict the possible hitting times. From k = 117 onward the stopped score is always exact.

The [per-budget intervals](results/certificates.csv) also show a post hoc result. The full gap first becomes negative at k = 22. An ordering can still reverse the sign at k = 29. Every ordering gives a negative gap from k = 30 through 128. This does not recover the exact crossover or reproduce the source study’s significance test. All 68 budgets share the same answers.

## What near-optimal means here

Require every question to stay within **0.05 percentage points** of the full score at every k = 61–128 for every possible suffix. The rule sees one question’s binary outcomes, with no information about future answers. Among fixed hit thresholds, 12 is the first to qualify. With 11, the worst item error is 0.07342 points. With 12, it is 0.03448 points or less. See [thresholds 1–24](results/thresholds.csv).

| Comparison under the same per-question tolerance | Expected draws on these counts | 12-hit excess |
|---|---:|---:|
| Earliest feasible stop with interval midpoints, bias allowed | 86,517.83 | 3.36545% |
| Lower bound if scores must also be in [0,1] and unbiased at k = 61 for every count | 89,117.72 | at most 0.35% |
| Corrected 12-hit rule | 89,429.55 | — |

The [cost proof](Theory.md#how-many-draws-are-necessary) combines the width of possible full scores with a constraint on how many paths may stop while keeping the reported failure score nonnegative and unbiased. The 0.35% figure depends on the archive’s mix of difficulties. Across all 129 possible single-question counts, the worst ratio to that stronger lower bound is 1.084834 or less. These comparisons exclude procedures promising accuracy only for the benchmark mean or allowing occasional violations. The stronger lower bound need not be attainable. See [cost by total](results/cost_bounds.csv).

Independently shuffling the 2,120 fixed banks gives a probability below **1.55 in a billion** of using more than one third of the original draws at batch size 1. This follows from a rational generating-function bound. The expected count only needs uniform ordering within each bank. Generating in blocks of four already costs 90,863.56 expected attempts, slightly above a third. See [batch sizes](results/batches.csv).

## What happens to output tokens?

Three separate [Qwen evaluations](https://github.com/nepersoned/priors-not-policies) include recorded output lengths on 200 harder MATH-500 problems, with 64 attempts each. The rule here uses 10 hits and covers k = 32–64 with a single-model error below 0.086 points. The [generation scripts for smaller models](https://github.com/nepersoned/priors-not-policies/blob/HEAD/colab/gen_live.py) and [7B](https://github.com/nepersoned/priors-not-policies/blob/HEAD/colab/gen_live_7b.py) record the number of output token IDs. We shuffle lengths together with grades, allowing correct and incorrect answers to have different lengths.

| Checkpoint | Full output tokens | Expected generation savings | Expected output-token savings |
|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 9,243,311 | 17.84% | 14.46% |
| Qwen2.5-Math-1.5B-Instruct | 8,398,774 | 58.75% | 52.47% |
| Qwen2.5-Math-7B-Instruct | 10,003,718 | 67.07% | 57.85% |

These are single-draw expectations. The [token cost table](results/token_costs.csv) includes larger batches. Output-token savings fell below generation savings in all three panels. The headline 67.04% measures generations only. GPU time, input tokens, utilization, verifier latency and energy remain unmeasured.

## Controls and limitations

- A first-hit indicator is already unbiased. It uses about 41,743 attempts in expectation across these banks. At k = 1, 16 and 61 its paired-gap RMSE against the fixed bank is 1.140, 0.609 and 0.446 percentage points. The proposed rule gives 0.232, 0.029 and 0.00005 points respectively. These two designs have different costs. At the maximum budget one hit is sufficient for exact scoring.
- Using the same first 100 stopped replays, the median worst absolute error in the paired gap over all budgets was 0.189 percentage points for the proposed method, 0.286 for using the observed prefix as a complete sample and 0.956 for the population beta-binomial fit from [Kazdan et al., equations 16–17](https://arxiv.org/abs/2510.05197). The last comparison holds the observed data fixed and changes only the estimator. Their original dynamic allocation and extrapolation task differs from ours. The naive prefix is already highly accurate at large k and occasionally has slightly lower RMSE there. The correction chiefly helps at lower k and supplies an unbiasedness guarantee.
- Counts from 13 public model and dataset combinations represent 10,529,760 generations. For the eight [Large Language Monkeys](https://arxiv.org/abs/2407.21787) panels with a 10,000-generation cap, stopping at 67 hits bounds single-model error by 0.094 percentage points at all k from 1,000 through 10,000. Expected savings vary from 33.1% to 98.5%. With the much harder requirement of covering k from 100 through 10,000, savings on Pythia-12B MATH fall to 4.0%. At a cap of 64 and k from 32 through 64, three Qwen panels save 17.8% to 67.1%. See results/costs.csv. Only the two DeepScaleR comparison panels were used for the headline paired replay.
- The sampling simulator draws exact random hitting times using the beta-binomial representation of the negative hypergeometric distribution. This is a simulation of uniformly shuffled **observed** outcomes. It places no beta prior on problem difficulty. The separate beta fit in the control is a parametric estimator.
- Sampling savings are counts of completions. A problem with no hits always uses the full budget. The verifier defines a success. Scoring errors survive the procedure. Adaptive feedback between attempts can break exchangeability. The method needs an accessible verifier during generation.
- In a live trial, fix the question set, scoring policy, cap, high-budget range, tolerances and batch size before sampling. Use a separate prespecified set of full runs as a reference. Measure total tokens and elapsed time on modern coding and math checkpoints. For direct finite-bank error checks, record the stopped scores and then privately finish those same banks. Independent full runs measure additional sampling variation. Compare with first-hit estimation, midpoint bounds, naive stopped scoring and published adaptive baselines on their intended budgets.

## Related work and novelty boundary

The fixed-budget score comes from [Chen et al.](https://arxiv.org/abs/2107.03374). Classical sequential binomial work includes [Girshick, Mosteller and Savage](https://doi.org/10.1214/aoms/1177731018), [DeGroot](https://doi.org/10.1214/aoms/1177706361) and [Wu and Wasan](https://www.mathnet.ru/eng/tvp2849). [Zhang, Wen and Chen](https://arxiv.org/abs/2612.08876) give adaptive intervals and discuss first-success sampling for a scalar target. [Kazdan et al.](https://arxiv.org/abs/2510.05197) allocate samples dynamically and fit a population model. [Prior work on extrapolation limits](https://github.com/andotheror/passk-forecasting-limits) addresses forecasting past the observed depth. Here difficult questions can still receive the full cap.

At a fixed cap, unbiasedness for every Bernoulli success probability already implies conditional unbiasedness for each total by [a polynomial identity](Theory.md#connection-to-classical-sequential-estimation). The research claim worth testing is the combination of a single stopped curve, a sharp paired finite-bank guarantee and a cost lower bound under the same accuracy requirement. Sequential unbiasedness alone has substantial precedent. The sources checked do not establish priority for the combination.

## Use the evaluator

The online implementation needs only the Python standard library. Supply a callback that generates and grades exactly the number of attempts requested, in a fixed order. This example simulates a verified stream.

```python
from stopped import evaluate

grades = iter([1] * 11 + [0] * 8 + [1] + [0] * 108)
record = evaluate(lambda size: [next(grades) for _ in range(size)],
                  n=128, r=12, batch_size=8)
assert (record.t, record.generated) == (20, 24)
print(record.estimate(1))       # 11/19, excluding the guaranteed terminal hit
print(record.full_interval(61)) # exact possible full scores given all 24 grades
curve = list(record.curve())    # float scores, k = 1..128
```

A hit on attempt 128 still requires the correction. Paid overshoot tightens the possible full-score interval and is excluded from the unbiased point estimate. Preserve a prespecified within-batch order, since response completion times can depend on correctness. For matched lists of records, `paired_gap(left, right, k)` returns the corrected right-minus-left gap and both endpoints of the possible full gap as exact fractions. An interval excluding zero certifies the direction of that finite comparison.

## Reproduce

The exact checks and online API work on Python 3.9 or later. For the full replay use Python 3.12 with NumPy 2.3.5 and SciPy 1.17.0. No GPU or model access is needed.

```sh
python certify.py
python -m unittest -v
python -m pip install -r requirements.txt
python pilot.py
python validate.py
```

- `certify.py` uses integer and rational arithmetic before display rounding. It regenerates the per-budget bounds, cost comparisons, thresholds, batch and token tables. [Exact output](results/certify.txt).
- `test_stopped.py` exhaustively checks small paths, sharp extrema, midpoint stopping, token inclusion, and batch accounting. It enumerates every feasible count and terminal state at the 128-answer cap, then independently computes the cost bound for all 129 totals.
- `pilot.py` regenerates the floating-point controls, cost panels and seeded replay. [Replay output](results/log.txt). Curve and replay CSV scores use fractions. Columns ending in `_pp` use percentage points.
- `validate.py` verifies the conditional identity at every count and budget for n = 128 and r = 12 using integers. It checks 67,578 small path/threshold/budget cases, shuffles the full comparison explicitly, and calculates a numerical Chernoff bound. [Validation output](results/check.txt).
- `python prepare.py --check --ordered` downloads and checks the upstream blobs against [sources.json](sources.json), compares both compact data files without replacing them, and regenerates [stored-order results](results/stored_order.csv). The 11 panels with individual binary grades support 19 panel/design checks. File order may differ from chronological generation order. Omit `--check` to rebuild the compact data. For offline reconstruction use `--folder PATH` with the manifest filenames.
- To rebuild the PDF, install `reportlab==4.4.9` and run `python make_note.py`.

The compact data include per-question success counts, caps and, where available, the total lengths of correct and incorrect outputs in that order. No problem text, reference answers or model responses are included.

| Source | Data | License copy |
|---|---|---|
| [Yang, Zhang and Chen, passk-inference](https://github.com/cafferychen777/passk-inference) | One pair of 1,060 prompt counts, covering OlympiadBench, Gaokao, AMC23 and AIME24 | data/dlicense.txt |
| [Kuancheng Ye, valoc](https://github.com/YYKKCC-kevin/valoc) using [ScalingIntelligence](https://huggingface.co/datasets/ScalingIntelligence/monkey_business) | Eight binary matrices reduced to per-question counts | data/vlicense.txt |
| [Jinhyung Bae, priors-not-policies](https://github.com/nepersoned/priors-not-policies) | Three sets of counts and output-token totals on 200 harder MATH-500 problems at 64 attempts | data/nlicense.txt |
