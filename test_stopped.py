"""Independent checks of the bounds, including all binary paths for small caps."""
import json
import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import islice, permutations, product
from math import comb, prod
from pathlib import Path

import certify as cert
from stopped import Transcript, evaluate, evaluate_pkpo, paired_gap
from study.rlvr import batched_states, fixed_states, moments, paid_by_grade, prefix_states
from study.variance_cost import METHODS, TerminalLaw, predictable_weights, tier


def run(bits, r, batch):
    it = iter(bits)
    calls = []

    def draw(size):
        calls.append(size)
        return [next(it) for _ in range(size)]

    rec = evaluate(draw, len(bits), r, batch)
    assert sum(calls) == rec.generated
    return rec


def target(n, c, k):
    return 1 - F(comb(n - c, k), comb(n, k))


class TestStopped(unittest.TestCase):
    def test_paths(self):
        for n in range(1, 8):
            for r in range(1, n + 1):
                scores = defaultdict(list)
                times = defaultdict(Counter)
                for bits in product([0, 1], repeat=n):
                    c = sum(bits)
                    stops = [i for i, x in enumerate(bits, 1) if x]
                    t = stops[r - 1] if c >= r else n
                    times[c][t] += 1
                    rec = run(bits, r, 1)
                    self.assertEqual(rec.t, t)
                    self.assertEqual(rec.hits, min(r, c))
                    for batch in {1, 2, 3, n + 1}:
                        other = run(bits, r, batch)
                        self.assertEqual(other.t, t)
                        paid = min(n, (t + batch - 1) // batch * batch)
                        self.assertEqual(other.generated, paid)
                        self.assertEqual(other.verified_hits, sum(bits[:paid]))
                        self.assertEqual(list(rec.curve()), list(other.curve()))
                    for k, approx in enumerate(rec.curve(), 1):
                        z = rec.estimate(k)
                        scores[c, k].append(z)
                        self.assertAlmostEqual(approx, float(z))
                        lo, hi = rec.full_interval(k)
                        self.assertLessEqual(lo, target(n, c, k))
                        self.assertGreaterEqual(hi, target(n, c, k))
                for c, freq in times.items():
                    self.assertEqual(freq, cert.time_weights(n, r, c))
                    self.assertEqual(F(sum(freq.elements()), sum(freq.values())), cert.cost(n, r, c))
                for k in range(1, n + 1):
                    errors = []
                    for c in range(n + 1):
                        z = scores[c, k]
                        u = target(n, c, k)
                        self.assertEqual(sum(z) / len(z), u)
                        self.assertEqual((min(z), u, max(z)), cert.bank_range(n, r, k, Counter([c])))
                        errors.extend(x - u for x in z)
                    self.assertEqual((max(errors), -min(errors)), cert.paired_extrema(n, r, k)[:2])

    def test_examples_and_invalid_inputs(self):
        self.assertEqual(run([1]*11 + [0]*8 + [1], 12, 16).estimate(1), F(11, 19))
        self.assertEqual(run([1], 1, 5).estimate(1), 1)
        self.assertEqual(run([0, 0, 1], 1, 3).estimate(2), 0)
        self.assertEqual(run([0, 0, 1], 1, 3).full_interval(2), (F(2, 3), F(2, 3)))
        self.assertEqual(paired_gap([run([0, 0], 1, 1)], [run([1, 0], 1, 1)], 1),
                         (1, F(1, 2), 1))
        for bad in [[], [1, 0], [2], [-1], [0.5], ["1"], [None]]:
            with self.assertRaises(ValueError):
                evaluate(lambda size: bad, 2, 1)
        for spec in [(0, 1, 1), (4, 0, 1), (1, 2, 1), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                evaluate(lambda size: [0], *spec)
        with self.assertRaises(ValueError):
            Transcript(8, 3, 4, 2, 4, 2)
        with self.assertRaises(ValueError):
            run([1], 1, 1).estimate(2)

    def test_midpoint_is_attainable(self):
        # Stop at the first narrow enough interval in the explicit prefix tree.
        for n in range(1, 7):
            for L in range(1, n + 1):
                for e in (F(0), F(1, 10), F(1, 4)):
                    opt, lower = cert.lower_bounds(n, L, e)
                    work = Counter()
                    for bits in product([0, 1], repeat=n):
                        for t in range(n + 1):
                            j = sum(bits[:t])
                            if all(target(n, j + n - t, k) - target(n, j, k) <= 2 * e
                                   for k in range(L, n + 1)):
                                work[sum(bits)] += t
                                break
                    for c in range(n + 1):
                        self.assertEqual(opt[c], F(work[c], comb(n, c)))
                        self.assertLessEqual(opt[c], lower[c])
                    for r in range(1, n + 1):
                        if all(max(cert.paired_extrema(n, r, k)[:2]) <= e
                               for k in range(L, n + 1)):
                            for c in range(n + 1):
                                self.assertLessEqual(lower[c], cert.cost(n, r, c))

    def test_all_feasible_pilot_states(self):
        # Enumerate every (hidden total, terminal state) pair directly, without
        # assuming where the extremes occur.
        n, r = 128, 12
        data = json.loads((Path(__file__).parent / "data/counts.json").read_text())
        banks = [Counter(data[key]["c"]) for key in ("Distill", "DeepScaleR")]
        for k in range(1, n + 1):
            over = under = F(0)
            per_count = {}
            scores = [Transcript(n, r, t, r, t, r).estimate(k) for t in range(r, n+1)]
            for c in range(n + 1):
                full = target(n, c, k)
                valid = scores[:n-c+1] if c >= r else [full]
                lo, hi = min(valid), max(valid)
                over = max(over, hi - full)
                under = max(under, full - lo)
                per_count[c] = (lo, full, hi)
            self.assertEqual((over, under), cert.paired_extrema(n, r, k)[:2])
            for bank in banks:
                means = tuple(sum(freq * per_count[c][i] for c, freq in bank.items())
                              / sum(bank.values()) for i in range(3))
                self.assertEqual(means, cert.bank_range(n, r, k, bank))

    def test_pilot_cost_by_separate_counting_argument(self):
        # Starting from T12, savings are possible only with 11 hits or
        # with 10 hits in the last three prefixes. Use a different PMF identity.
        n, L, e = 128, 61, F(1, 2000)
        def prob(t, j, c):
            if j > c or t < j:
                return F(0)
            return F(comb(c, j) * comb(n-c, t-j), comb(n, t))

        delta = 1 - target(n, 11, L) - e
        alpha = {}
        for t in range(11, n):
            alpha[t] = min([F(1)] + [(1 - target(n, c, L)) / (delta * prob(t, 11, c))
                                     for c in range(11, n + 1) if prob(t, 11, c)])
        opt, lower = cert.lower_bounds(n, L, e)
        for c in range(n + 1):
            base = cert.cost(n, 12, c) - sum(prob(t, 10, c) for t in (125, 126, 127))
            self.assertEqual(opt[c], base - sum(prob(t, 11, c) for t in alpha))
            self.assertEqual(lower[c], base - sum(a * prob(t, 11, c) for t, a in alpha.items()))
        data = json.loads((Path(__file__).parent / "data/counts.json").read_text())
        counts = data["DeepScaleR"]["c"] + data["Distill"]["c"]
        self.assertAlmostEqual(float(sum(lower[c] for c in counts)), 89117.72497364, places=7)

    def test_token_inclusion(self):
        # Mark one answer and enumerate its position and all orders of the others.
        for n in range(1, 7):
            for r in range(1, n+1):
                for batch in (1, 2, 4, n):
                    included = Counter()
                    for rest in product([0, 1], repeat=n-1):
                        for pos in range(n):
                            bits = rest[:pos] + (1,) + rest[pos:]
                            if run(bits, r, batch).generated > pos:
                                included[sum(rest)] += 1
                    for c in range(n):
                        self.assertEqual(F(included[c], n * comb(n-1, c)),
                                         cert.inclusion(n, r, c, batch))

    def test_tail_against_enumeration(self):
        for n in range(1, 6):
            for r in range(1, n + 1):
                counts = Counter([r, n, n - 1])
                z = F(26, 25)
                times = [[run(bits, r, 1).t for bits in product((0, 1), repeat=n)
                          if sum(bits) == c] for c in counts.elements()]
                draws = [sum(row) for row in product(*times)]
                budget = 3*n
                bound = cert.cost_tail(n, r, counts, budget, z)
                raw = sum(z**(v - budget) for v in draws) / len(draws)
                self.assertLessEqual(F(draws.count(budget), len(draws)), bound)
                self.assertTrue(raw <= bound < raw + F(1, 10**20))


class TestPolicyGradient(unittest.TestCase):
    @staticmethod
    def pkpo(bits, k, r, batch):
        stream = iter(bits)
        return evaluate_pkpo(lambda size: list(islice(stream, size)), len(bits), k, r, batch)

    def test_pivotal_conditioning_and_lossless_boundary(self):
        for n in range(1, 7):
            for k, r, batch in product(range(1, n + 1), range(1, n + 1), {1, 2, 3, n + 1}):
                if r == 1 and batch < k:
                    with self.assertRaises(ValueError):
                        evaluate_pkpo(lambda size: self.fail("invalid design drew rollouts"), n, k, r, batch)
                    continue
                frequencies = defaultdict(list)
                weights = {}
                for bits in product((0, 1), repeat=n):
                    rec, weight = self.pkpo(bits, k, r, batch)
                    state = rec.generated, rec.verified_hits
                    frequencies[state].append(sum(bits[:k]) == 1)
                    weights.setdefault(state, weight)
                    self.assertEqual(weight, weights[state])
                    if r >= min(n, n - k + 2) or batch >= n:
                        full = F(comb(n - sum(bits), k - 1), comb(n, k))
                        for pos, hit in enumerate(bits):
                            self.assertEqual(hit * (pos < rec.generated) * weight, hit * full)
                for state, indicators in frequencies.items():
                    self.assertEqual(state[1] * weights[state], F(sum(indicators), len(indicators)))

    def test_exact_softmax_gradient_and_biased_shortcuts(self):
        probs = (F(1, 10), F(2, 10), F(3, 10), F(4, 10))
        good = (1, 0, 1, 0)
        pass_rate = sum(prob * hit for prob, hit in zip(probs, good))
        for n, k, r, batch in [(4, 2, 2, 1), (5, 3, 2, 2), (4, 4, 2, 3), (3, 1, 1, 1)]:
            expected = [k * (1-pass_rate)**(k-1) * prob * (hit-pass_rate)
                        for prob, hit in zip(probs, good)]
            means = [[F(0)] * len(probs) for _ in range(4)]
            for actions in product(range(len(probs)), repeat=n):
                bits = tuple(good[action] for action in actions)
                rec, pivotal = self.pkpo(bits, k, r, batch)
                mass = prod(probs[action] for action in actions)
                scores = rec.prefix_advantages(k, baseline=F(1, 3))
                naive = (F(comb(rec.generated-rec.verified_hits, k-1), comb(rec.generated, k))
                         if rec.generated >= k else F(0))
                for mean, weights in zip(means, (scores, [hit*pivotal for hit in bits[:rec.generated]],
                                                 [value*n/rec.generated for value in scores],
                                                 [hit*naive for hit in bits[:rec.generated]])):
                    total = sum(weights)
                    for label, prob in enumerate(probs):
                        observed = sum(w for w, action in zip(weights, actions) if action == label)
                        mean[label] += mass * (observed - total * prob)
            self.assertEqual(means[0], expected)
            self.assertEqual(means[1], expected)
            if (n, k, r, batch) == (4, 2, 2, 1):
                self.assertNotEqual(means[2], expected)
                self.assertNotEqual(means[3], expected)

    def test_population_variance_from_action_paths(self):
        probs = (F(3, 10), F(1, 10), F(3, 10), F(3, 10))
        n, k, r, batch = 5, 3, 2, 3
        rate = sum(probs[:2])
        truth = [k * (1-rate)**(k-1) * prob * (int(label < 2)-rate)
                 for label, prob in enumerate(probs)]
        risks = [F(0)] * 3
        paid = F(0)
        for actions in product(range(len(probs)), repeat=n):
            mass = prod(probs[action] for action in actions)
            bits = tuple(int(action < 2) for action in actions)
            rec, weight = self.pkpo(bits, k, r, batch)
            paid += mass * rec.generated
            full = F(comb(n-sum(bits), k-1), comb(n, k))
            for idx, weights in enumerate(([full * hit for hit in bits], rec.prefix_advantages(k),
                                           [weight * hit for hit in bits[:rec.generated]])):
                total = sum(weights)
                for label, prob in enumerate(probs):
                    component = sum(w for w, action in zip(weights, actions) if action == label) - prob * total
                    risks[idx] += mass * (component - truth[label])**2
        self.assertEqual(moments(fixed_states(n, k, rate), k, rate), (n, risks[0]))
        self.assertEqual(moments(prefix_states(n, k, r, batch, rate), k, rate), (paid, risks[1]))
        self.assertEqual(moments(batched_states(n, k, r, batch, rate), k, rate), (paid, risks[2]))

    def test_archive_subbank_tokens_by_enumeration(self):
        grades, tokens = (1, 0, 1, 0, 0, 1), (4, 9, 2, 7, 3, 8)
        cap, threshold, batch = 5, 2, 3
        costs = []
        for order in permutations(range(len(grades)), cap):
            rec = run(tuple(grades[pos] for pos in order), threshold, batch)
            costs.append((rec.generated, sum(tokens[pos] for pos in order[:rec.generated])))
        good, bad = paid_by_grade(len(grades), sum(grades), cap, threshold, batch)
        good_mean = F(sum(length for hit, length in zip(grades, tokens) if hit), sum(grades))
        bad_mean = F(sum(length for hit, length in zip(grades, tokens) if not hit), len(grades)-sum(grades))
        self.assertEqual(tuple(F(sum(values), len(costs)) for values in zip(*costs)),
                         (good+bad, good*good_mean + bad*bad_mean))


class TestVarianceCost(unittest.TestCase):
    def test_all_methods_by_conditioning_complete_action_paths(self):
        cap, k, threshold = 4, 3, 2
        probs = (F(3, 10), F(1, 10), F(3, 10), F(3, 10))
        prob = sum(probs[:2])
        law = TerminalLaw(cap, prob)
        _, cost, paid4, ref, alpha, value_alpha, frozen_alpha, ratios = next(law.compare(k, law.thresholds(k), (threshold,)))
        failure_scale = (k*prob**2*9+4)/(9*prob*(1-prob)+3*prob+4*(1-prob))
        truth = tuple(k*(1-prob)**(k-1)*mass*(int(label < 2)-prob) for label, mass in enumerate(probs))
        groups = defaultdict(lambda: [F(0), [[F(0)]*4 for _ in range(6)]])
        full_risk = time = ordered_gate_risk = F(0)
        for actions in product(range(4), repeat=cap):
            mass = prod(probs[action] for action in actions)
            bits = tuple(int(action < 2) for action in actions)
            rec = run(bits, threshold, 1)
            gate = predictable_weights(bits[:rec.t], k, 1)
            decay = [value*(1-prob)**(k-pos) if value else 0 for pos, value in enumerate(gate)]
            frozen = [value*F(3, 4)**(k-pos) if value else 0 for pos, value in enumerate(gate)]
            fail = -int(not any(bits[:k]))
            unique = int(sum(bits[:k]) == 1)
            raw = rec.estimate(k)-1
            key = tuple(sorted(actions[:rec.t]))
            entry = groups[key]
            entry[0] += mass
            time += mass*rec.t
            full = F(comb(cap-sum(bits), k-1), comb(cap, k))
            for label, prior in enumerate(probs):
                scores = [int(action == label)-prior for action in actions]
                base = raw*sum(scores[:rec.t])
                control = sum(w*s for w, s in zip(gate, scores))
                values = (base, control, fail*sum(scores[:k]),
                          unique*sum(hit*s for hit, s in zip(bits[:k], scores)),
                          sum(w*s for w, s in zip(decay, scores)), sum(w*s for w, s in zip(frozen, scores)))
                for total, value in zip(entry[1], values):
                    total[label] += mass*value
                full_risk += mass*(full*sum(hit*s for hit, s in zip(bits, scores))-truth[label])**2
                ordered_gate_risk += mass*(base+control-truth[label])**2
        means = [[F(0)]*4 for _ in METHODS]
        risks = [F(0)]*len(METHODS)
        orthogonal = [F(0), F(0)]
        for mass, totals in groups.values():
            for label in range(4):
                raw, gate, fail, unique, value, frozen = (total[label]/mass for total in totals)
                estimates = (raw, raw+gate, raw+alpha*gate, fail, unique, (fail+unique)/2,
                             raw+value_alpha*value, fail+failure_scale*value, raw+frozen_alpha*frozen)
                for idx, estimate in enumerate(estimates):
                    means[idx][label] += mass*estimate
                    risks[idx] += mass*(estimate-truth[label])**2
                orthogonal[0] += mass*estimates[2]*gate
                orthogonal[1] += mass*estimates[6]*value
        self.assertTrue(all(tuple(mean) == truth for mean in means))
        self.assertEqual(orthogonal, [0, 0])
        self.assertEqual((cost, paid4, ref), (time, cap, full_risk))
        self.assertEqual(ratios, tuple(risk*time/(full_risk*cap) for risk in risks))
        self.assertLessEqual(risks[1], ordered_gate_risk)

    def test_scalar_oracle_and_edge_classifications(self):
        law = TerminalLaw(5, F(4, 5))
        for k in (3, 1, 5):
            rows = list(law.compare(k, law.thresholds(k), range(1, 6)))
            for model, _, _, _, _, _, _, etas in rows:
                if model == 'bernoulli_logit':
                    self.assertEqual(etas[METHODS.index('oracle_failure_value_rb')], 0)
                else:
                    self.assertGreater(etas[METHODS.index('oracle_failure_value_rb')], 0)
            self.assertEqual(rows[0][-1][4] is None, k > 1)
            self.assertEqual(rows[-1][-1][4], 1)
        self.assertEqual([tier(value) for value in (None, F(1, 3), F(1, 2), 1-F(1, 10**80), 1)],
                         ['NA', '3x+', '2x+', 'win', 'tie'])


if __name__ == "__main__":
    unittest.main()
