"""CPU evidence for stopped binary PKPO. Run from the root: python -m study.rlvr."""
import json
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb, exp, log
from random import Random

from certify import ROOT, inclusion, write_rows
from stopped import Transcript, _pivotal_weight, evaluate_pkpo


def fixed_states(cap, k, prob):
    for hits in range(cap + 1):
        mass = comb(cap, hits) * prob**hits * (1-prob)**(cap-hits)
        yield mass, cap, hits, cap-hits, F(comb(cap-hits, k-1), comb(cap, k)), 0


def batched_states(cap, k, threshold, batch, prob):
    for before in range(0, cap, batch):
        last = min(batch, cap-before)
        paid = before + last
        counts = Counter()
        for early in range(min(before + 1, threshold)):
            for extra in range(last + 1):
                hits = early + extra
                if paid == cap or hits >= threshold:
                    counts[hits] += comb(before, early) * comb(last, extra)
        for hits, orders in counts.items():
            mass = orders * prob**hits * (1-prob)**(paid-hits)
            weight = _pivotal_weight(before, last, hits, threshold, k)
            yield mass, paid, hits, paid-hits, weight, 0


def prefix_states(cap, k, threshold, batch, prob):
    for time, hits, orders in (
            [(cap, hits, comb(cap, hits)) for hits in range(threshold)] +
            [(time, threshold, comb(time-1, threshold-1)) for time in range(threshold, cap+1)]):
        paid = min(cap, (time + batch-1) // batch * batch)
        rec = Transcript(cap, threshold, time, hits, paid, hits)
        weight = rec.estimate(k) - 1
        yield orders * prob**hits * (1-prob)**(time-hits), paid, hits, time-hits, weight, weight


def moments(states, k, prob):
    """Exact trace covariance for four softmax logits, including within-grade noise."""
    hit_norm, miss_norm = F(5, 8), F(1, 2)
    truth = k * prob * (1-prob)**k
    mass_sum = mean = variance = cost = F(0)
    for mass, paid, hits, misses, positive, negative in states:
        amplitude = positive * hits * (1-prob) - negative * misses * prob
        within = hits * positive**2 * (1-hit_norm) + misses * negative**2 * (1-miss_norm)
        variance += mass * (within + (amplitude-truth)**2 * (hit_norm+miss_norm))
        mean += mass * amplitude
        cost += mass * paid
        mass_sum += mass
    assert mass_sum == 1 and mean == truth
    return cost, variance


def moment_report():
    rows = []
    for cap, k, threshold, batch in ((16, 8, 2, 2), (16, 16, 2, 2), (128, 61, 12, 4)):
        lossless = min(cap, cap-k+2)
        for prob in (F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2), F(4, 5)):
            full = moments(fixed_states(cap, k, prob), k, prob)
            small = moments(fixed_states(k, k, prob), k, prob)
            stop = moments(batched_states(cap, k, threshold, batch, prob), k, prob)
            same = moments(batched_states(cap, k, lossless, batch, prob), k, prob)
            small_same = moments(batched_states(k, k, 2, batch, prob), k, prob)
            prefix = moments(prefix_states(cap, k, threshold, batch, prob), k, prob)
            assert full[1] == same[1] <= stop[1] <= small[1] == small_same[1]
            assert stop[0] == prefix[0]
            for name, limit, rule, (cost, variance) in (
                    ('fixed_n', cap, cap, full), ('lossless_n', cap, lossless, same),
                    ('fixed_k', k, k, small), ('lossless_k', k, 2, small_same),
                    ('stopped_pkpo', cap, threshold, stop), ('prefix_lr', cap, threshold, prefix)):
                rows.append((cap, k, prob, name, limit, rule, batch, cost, variance,
                             cap/cost, variance/full[1], cap*full[1]/(cost*variance)))
    write_rows('rlvr_moments.csv', 'reference_n k p method cap r batch expected_draws trace_variance '
               'rollout_factor variance_ratio equal_precision_work_factor', rows)


@lru_cache(maxsize=32768)
def paid_by_grade(bank, correct, cap, threshold, batch):
    """Random cap-subbank, then random order. No fitted Bernoulli pass rate."""
    paid_hits = paid_misses = F(0)
    for hits in range(max(0, cap-bank+correct), min(correct, cap)+1):
        mass = F(comb(correct, hits)*comb(bank-correct, cap-hits), comb(bank, cap))
        if hits:
            paid_hits += mass * hits * inclusion(cap, threshold, hits-1, batch)
        if hits < cap:
            paid_misses += mass * (cap-hits) * inclusion(cap, threshold, hits, batch)
    return paid_hits, paid_misses


def archive_report():
    panels = json.loads((ROOT / 'data/counts.json').read_text())
    lengths = json.loads((ROOT / 'data/token_totals.json').read_text())
    rows = []
    for name, panel in panels.items():
        bank, counts = panel['n'], panel['c']
        designs = [(16, k, threshold, batch) for k, threshold in ((8, 2), (8, 10), (16, 2))
                   for batch in (1, 2, 4, 8, 16)]
        if name in ('Distill', 'DeepScaleR'):
            designs.append((128, 61, 12, 4))
        for cap, k, threshold, batch in designs:
            draws = sum(freq * sum(paid_by_grade(bank, correct, cap, threshold, batch))
                        for correct, freq in Counter(counts).items())
            full_tokens = paid_tokens = token_factor = None
            if name in lengths:
                assert len(counts) == len(lengths[name])
                full_tokens = F(cap, bank) * sum(sum(pair) for pair in lengths[name])
                paid_tokens = F(0)
                for correct, (good_tokens, bad_tokens) in zip(counts, lengths[name]):
                    good, bad = paid_by_grade(bank, correct, cap, threshold, batch)
                    if correct:
                        paid_tokens += good * F(good_tokens, correct)
                    if correct < bank:
                        paid_tokens += bad * F(bad_tokens, bank-correct)
                token_factor = full_tokens / paid_tokens
            rows.append((name, len(counts), bank, cap, k, threshold, batch,
                         threshold >= min(cap, cap-k+2) or batch >= cap, draws/len(counts),
                         cap*len(counts)/draws, full_tokens, paid_tokens, token_factor))
    write_rows('rlvr_archive.csv', 'panel prompts bank n k r batch pathwise_full_pkpo expected_draws '
               'rollout_factor full_output_tokens expected_output_tokens output_token_factor', rows)


INITIAL_RATES = (1/32, 1/16, 1/8, 1/4, 1/2, 3/4)
TRAIN_STEPS = 96
TRAIN_SEEDS = 24
LEARNING_RATE = 0.8


def initial_policy():
    logits = []
    for prompt, rate in enumerate(INITIAL_RATES):
        odds = log(rate / (1-rate))
        branch = [odds-0.4, odds+0.4]
        logits.append([log(2/3)] + [value if (route ^ (prompt % 2)) else -value
                                    for route, value in enumerate(branch)])
    return logits


def probabilities(logits):
    return [1 / (1 + exp(-value)) for value in logits]


def objective(policy, k):
    total = 0.0
    for prompt, logits in enumerate(policy):
        route_prob, *answer_probs = probabilities(logits)
        pass_rate = sum(route_mass * (answer_prob if (route ^ (prompt % 2)) else 1-answer_prob)
                        for route, (route_mass, answer_prob) in
                        enumerate(zip((1-route_prob, route_prob), answer_probs)))
        total += 1 - (1-pass_rate)**k
    return total / len(policy)


def train_group(logits, prompt, rng, cap, k, threshold, batch):
    """One on-policy two-token group. Only the callback generates trajectories."""
    probs = probabilities(logits)
    successful = []

    def draw(size):
        grades = []
        for _ in range(size):
            route = int(rng.random() < probs[0])
            answer = int(rng.random() < probs[1+route])
            hit = (route ^ answer) == prompt % 2
            grades.append(hit)
            if hit:
                successful.append((route, answer))
        return grades

    if threshold is None:
        hits = sum(draw(cap))
        weight = F(comb(cap-hits, k-1), comb(cap, k))
        paid = cap
    else:
        rec, weight = evaluate_pkpo(draw, cap, k, threshold, batch)
        paid = rec.generated
    grad = [0.0] * len(logits)
    for route, answer in successful:
        grad[0] += route - probs[0]
        grad[1+route] += answer - probs[1+route]
    for coord, value in enumerate(grad):
        logits[coord] += LEARNING_RATE * float(weight) * value / len(INITIAL_RATES)
    return paid, bool(weight and successful)


def train(seed, k, method, reference=()):
    policy = initial_policy()
    cap, threshold = {'fixed_n': (16, None), 'stopped_pkpo': (16, 2),
                      'lossless_n': (16, 16-k+2), 'lossless_k': (k, 2)}[method]
    reserve = 16 * len(policy)
    budget = TRAIN_STEPS * reserve
    draws = steps = informative = 0
    checkpoints = []
    start = objective(policy, k)
    fixed_draws = fixed_informative = 0
    fixed_score = start
    max_gap = 0.0
    while budget - draws >= reserve:
        for prompt, logits in enumerate(policy):
            rng = Random((seed << 40) + (steps << 8) + prompt)
            paid, nonzero = train_group(logits, prompt, rng, cap, k, threshold, 2)
            draws += paid
            informative += nonzero
        steps += 1
        if steps <= TRAIN_STEPS:
            params = tuple(value for logits in policy for value in logits)
            if method == 'fixed_n':
                checkpoints.append(params)
            elif reference:
                max_gap = max(max_gap, max(abs(value-other) for value, other in
                                           zip(params, reference[steps-1])))
        if steps == TRAIN_STEPS:
            fixed_draws, fixed_informative, fixed_score = draws, informative, objective(policy, k)
    assert steps >= TRAIN_STEPS and 0 <= budget-draws < reserve
    if method == 'lossless_n' or (method == 'stopped_pkpo' and k == 16):
        assert len(reference) == TRAIN_STEPS and max_gap == 0
    row = (seed, k, method, TRAIN_STEPS, start, fixed_score, fixed_draws, fixed_informative,
           max_gap, budget, steps, draws, objective(policy, k))
    return row, checkpoints


def training_report():
    rows = []
    for k in (8, 16):
        for seed in range(TRAIN_SEEDS):
            full, reference = train(seed, k, 'fixed_n')
            rows.append(full)
            for method in (('stopped_pkpo', 'lossless_n', 'lossless_k') if k == 8 else ('stopped_pkpo',)):
                row, _ = train(seed, k, method, reference)
                rows.append(row)
    write_rows('rlvr_training.csv', 'seed k method fixed_updates initial_pass_at_k fixed_update_pass_at_k '
               'fixed_update_rollouts fixed_update_nonzero_groups max_parameter_gap_vs_full_at_fixed_updates '
               'rollout_budget budget_updates budget_rollouts budget_pass_at_k', rows)


if __name__ == '__main__':
    moment_report()
    archive_report()
    training_report()