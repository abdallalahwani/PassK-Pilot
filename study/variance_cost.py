"""CPU variance-cost diagnostic for binary stopped gradients; see study/RLVR.md."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from io import TextIOWrapper
from math import comb, lcm
from operator import add
from pathlib import Path
from typing import NamedTuple

from certify import OUT


CAPS = (8, 16, 32, 64, 128)
RATES = tuple(map(F, ('0.01', '0.05', '0.10', '0.25', '0.5', '0.8')))
CALIBRATION = F(1, 4)
METHODS = ('raw', 'predictable_rb', 'oracle_gate_rb', 'failure_rb', 'pivotal_rb', 'half_mix_rb',
           'oracle_value_rb', 'oracle_failure_value_rb', 'frozen_value_rb')


def credit_numerators(length, hits, terminal_hit, k):
    """Integer total score credits per grade over all compatible prefix orders.

    Return (orders, all-fail orders, predictable control on hits and misses,
    unique-hit orders). The last field is not usable when a design can stop
    at its first success before k. The others are valid even in that case.
    """
    slots, movable = length-int(terminal_hit), hits-int(terminal_hit)
    orders = comb(slots, movable)
    left = slots - min(k, slots)
    all_fail = comb(slots-k, movable) if k <= slots else 0
    first_hit = orders-all_fail
    prior_misses = comb(slots, movable+1) - comb(left, movable+1)
    if k <= slots:
        unique = k * comb(slots-k, movable-1) if movable else 0
    else:
        unique = orders * int(hits == 1)
    return orders, all_fail, first_hit, prior_misses, unique


def predictable_weights(grades, k, stopped_reward, scale=1):
    """Ordered weights through T; scale must be chosen before the group."""
    seen_hit = False
    weights = []
    for step, grade in enumerate(grades, 1):
        baseline = 1 - scale * (step <= k and not seen_hit)
        weights.append(stopped_reward - baseline)
        seen_hit = seen_hit or bool(grade)
    return weights


@lru_cache(maxsize=None)
def common_scale(cap):
    orders = {comb(length, hits) for length in range(cap+1) for hits in range(length+1)}
    return lcm(*orders) * lcm(*range(1, cap+1))


class Terms(NamedTuple):
    mass: int
    time: int
    paid4: int
    raw_mean: int
    control_mean: int
    fail_mean: int
    hit_mean: int
    raw_sq: int
    raw_noise: int
    control_sq: int
    control_noise: int
    raw_control: int
    raw_control_noise: int
    fail_sq: int
    fail_noise: int
    hit_sq: int
    hit_noise: int
    fail_hit: int
    value_mean: int
    value_sq: int
    value_noise: int
    raw_value: int
    raw_value_noise: int
    fail_value: int
    fail_value_noise: int
    frozen_mean: int
    frozen_sq: int
    frozen_noise: int
    raw_frozen: int
    raw_frozen_noise: int


class TerminalLaw:
    """Integer terminal masses and second moments with shared denominators."""

    def __init__(self, cap, prob):
        if cap < 1 or not 0 < prob < 1:
            raise ValueError('need n >= 1 and 0 < p < 1 (nondegenerate reference variance)')
        self.cap = cap
        self.hit, self.den = prob.as_integer_ratio()
        self.miss = self.den-self.hit
        self.scale = common_scale(cap)
        self.mass_den = self.den**cap
        self.density = [[self.hit**hits * self.miss**(length-hits) * self.den**(cap-length)
                         for hits in range(length+1)] for length in range(cap+1)]
        self.powers = [self.den**step for step in range(cap+1)]
        self.value_counts = {}
        self.frozen_powers = [CALIBRATION.denominator**step for step in range(cap+1)]
        self.frozen_counts = {}
        self.at_calibration = prob == CALIBRATION

    def value_orders(self, length, hits, at_hit, k, orders, failed, frozen=False):
        """Time-weighted eligible slots per grade, scaled by the rate denominator to k."""
        counts, powers, miss = ((self.frozen_counts, self.frozen_powers, CALIBRATION.denominator-CALIBRATION.numerator)
                                if frozen else (self.value_counts, self.powers, self.miss))
        key = length, hits, at_hit
        step, prior_fail, positive, negative = counts.get(key, (0, orders, 0, 0))
        if step > k:
            step, prior_fail, positive, negative = 0, orders, 0, 0
        slots, movable = length-int(at_hit), hits-int(at_hit)
        for pos in range(step+1, k+1):
            no_hit = failed if pos == k else (comb(slots-pos, movable) if pos <= slots else 0)
            positive = miss*(positive + powers[pos-1]*(prior_fail-no_hit))
            negative = miss*(negative + powers[pos-1]*no_hit)
            prior_fail = no_hit
        counts[key] = (k, prior_fail, positive, negative)
        return positive, negative

    def terms(self, length, hits, at_hit, k):
        orders, failed, control_hit, control_miss, unique = credit_numerators(length, hits, at_hit, k)
        misses = length-hits
        density = self.density[length][hits]
        mass = density*orders
        base = density*(self.scale//orders)
        good = 3*(base//hits)*self.den**2 if hits else 0
        bad = 4*(base//misses)*self.den**2 if misses else 0
        raw_hit, raw_miss = -failed*hits, -failed*misses
        failure = -k*failed
        raw = self.miss*raw_hit - self.hit*raw_miss
        control = self.miss*control_hit - self.hit*control_miss
        negative, positive = -self.hit*failure, self.miss*unique
        value_hit, value_miss = self.value_orders(length, hits, at_hit, k, orders, failed)
        value = self.miss*value_hit - self.hit*value_miss
        frozen_hit, frozen_miss = ((value_hit, value_miss) if self.at_calibration else
                       self.value_orders(length, hits, at_hit, k, orders, failed, frozen=True))
        frozen = self.miss*frozen_hit - self.hit*frozen_miss
        return Terms(mass, length*mass, min(self.cap, (length+3)//4*4)*mass,
                     density*raw, density*control, density*negative, density*positive,
                     base*raw**2, good*raw_hit**2 + bad*raw_miss**2,
                     base*control**2, good*control_hit**2 + bad*control_miss**2,
                     base*raw*control, good*raw_hit*control_hit + bad*raw_miss*control_miss,
                     base*negative**2, bad*failure**2, base*positive**2, good*unique**2,
                     base*negative*positive, density*value, base*value**2,
                     good*value_hit**2 + bad*value_miss**2, base*raw*value,
                     good*raw_hit*value_hit + bad*raw_miss*value_miss,
                     base*negative*value, bad*failure*value_miss,
                     density*frozen, base*frozen**2, good*frozen_hit**2 + bad*frozen_miss**2,
                     base*raw*frozen, good*raw_hit*frozen_hit + bad*raw_miss*frozen_miss)

    def thresholds(self, k):
        """Disjoint cap misses plus r-th-hit states, keeping hits at the cap distinct."""
        if not 1 <= k <= self.cap:
            raise ValueError('need 1 <= k <= n')
        misses = [0]*len(Terms._fields)
        totals = {}
        for threshold in range(1, self.cap+1):
            misses = list(map(add, misses, self.terms(self.cap, threshold-1, False, k)))
            accum = misses
            for time in range(threshold, self.cap+1):
                accum = list(map(add, accum, self.terms(time, threshold, True, k)))
            totals[threshold] = Terms(*accum)
        return totals

    def compare(self, k, thresholds, selected):
        cap = self.cap
        target = k*self.hit*self.miss**k * self.den**(cap-k)
        extra = self.den**max(0, 2*k-cap)
        norm = self.scale * k**2*self.hit**2*self.miss**(2*k)*self.den**max(0, cap-2*k)
        denom = 8 * self.scale * self.den**(max(cap, 2*k)+2)
        for threshold in selected:
            state = thresholds[threshold]
            pivotal_ok = threshold >= 2 or k == 1
            assert state.mass == self.mass_den and state.raw_mean == state.fail_mean == target
            assert state.control_mean == state.value_mean == state.frozen_mean == 0
            assert not pivotal_ok or state.hit_mean == target
            cost, paid4 = F(state.time, self.mass_den), F(state.paid4, self.mass_den)
            for model, mean_norm, noise in (('four_logit_trace', 9, 1), ('bernoulli_logit', 8, 0)):
                def second(square, scatter):
                    return extra*(mean_norm*square + noise*scatter)

                center = mean_norm*norm
                ref = thresholds[cap]
                reference = second(ref.hit_sq, ref.hit_noise)-center
                raw = second(state.raw_sq, state.raw_noise)-center
                control = second(state.control_sq, state.control_noise)
                cross = second(state.raw_control, state.raw_control_noise)
                alpha = F(-cross, control) if control else F(0)
                optimal = raw + alpha*cross
                gate = raw + 2*cross + control
                failure = second(state.fail_sq, state.fail_noise)-center
                pivotal = second(state.hit_sq, state.hit_noise)-center if pivotal_ok else None
                mixed = (F(failure+pivotal+2*(second(state.fail_hit, 0)-center), 4)
                         if pivotal is not None else None)
                value_sq = second(state.value_sq, state.value_noise)
                value_cross = second(state.raw_value, state.raw_value_noise)
                alpha_scaled = F(-value_cross, value_sq) if value_sq else F(0)
                value_optimal = raw + alpha_scaled*value_cross
                failure_scale = F(k*self.hit**2*mean_norm + noise*4*self.den**2,
                                  self.hit*self.miss*mean_norm + noise*(3*self.hit + 4*self.miss)*self.den)
                failure_scaled = failure_scale/self.powers[k]
                failure_value = failure + failure_scaled*(2*second(state.fail_value, state.fail_value_noise)
                                                           + failure_scaled*value_sq)
                frozen_alpha = calibration_coefficients(cap, k)[threshold, noise]
                frozen_scaled = frozen_alpha/self.frozen_powers[k]
                frozen = raw + frozen_scaled*(2*second(state.raw_frozen, state.raw_frozen_noise)
                                              + frozen_scaled*second(state.frozen_sq, state.frozen_noise))
                variances = (raw, gate, optimal, failure, pivotal, mixed, value_optimal, failure_value, frozen)
                assert reference > 0 and 0 <= optimal <= min(raw, gate)
                assert value_optimal <= raw and (noise or failure_value == 0)
                assert not self.at_calibration or frozen == value_optimal
                assert all(value is None or value >= 0 for value in variances)
                if pivotal_ok:
                    assert pivotal >= reference
                    if threshold >= min(cap, cap-k+2):
                        assert pivotal == reference
                factor = cost/(cap*reference)
                etas = tuple(None if value is None else factor*value for value in variances)
                yield model, cost, paid4, F(reference, denom), alpha, alpha_scaled*self.powers[k], frozen_alpha, etas


@lru_cache(maxsize=8)
def calibration_law(cap):
    return TerminalLaw(cap, CALIBRATION)


@lru_cache(maxsize=256)
def calibration_coefficients(cap, k):
    """Depends on the design and score model, never on the test pass rate or group."""
    law = calibration_law(cap)
    result = {}
    for threshold, state in law.thresholds(k).items():
        for weight, noise in ((9, 1), (8, 0)):
            square = weight*state.value_sq + noise*state.value_noise
            cross = weight*state.raw_value + noise*state.raw_value_noise
            result[threshold, noise] = F(-cross*law.powers[k], square) if square else F(0)
    return result


def tier(eta):
    if eta is None:
        return 'NA'
    if eta <= F(1, 3):
        return '3x+'
    if eta <= F(1, 2):
        return '2x+'
    if eta < 1:
        return 'win'
    return 'tie' if eta == 1 else 'loss'


HEADER = ('n', 'k', 'r', 'p', 'score_model', 'expected_T', 'expected_paid_B4',
          'var_fixed_pkpo', 'oracle_alpha', 'oracle_value_alpha', 'frozen_value_alpha', *('eta_'+name for name in METHODS),
          *('tier_'+name for name in METHODS))


def grid_rows(cap, prob, exact=False, cell=None):
    law = TerminalLaw(cap, prob)
    for k in ([cell[0]] if cell else range(1, cap+1)):
        totals = law.thresholds(k)
        for threshold in ([cell[1]] if cell else range(1, cap+1)):
            if not 1 <= threshold <= cap:
                raise ValueError('need 1 <= r <= n')
            for model, cost, paid, reference, alpha, value_alpha, frozen_alpha, etas in law.compare(k, totals, (threshold,)):
                numbers = (cost, paid, reference, alpha, value_alpha, frozen_alpha, *etas)
                yield (cap, k, threshold, str(prob), model,
                       *('' if num is None else str(num) if exact else format(float(num), '.12g')
                         for num in numbers), *(tier(value) for value in etas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--caps', type=int, nargs='+', default=CAPS)
    parser.add_argument('--rates', type=F, nargs='+', default=RATES)
    parser.add_argument('--output', type=Path, default=OUT/'rlvr_variance_cost.csv.gz')
    parser.add_argument('--exact', action='store_true', help='serialize all grid values as fractions')
    parser.add_argument('--cell', nargs=4, metavar=('N', 'K', 'R', 'P'), help='print just this cell as exact fractions')
    args = parser.parse_args()
    if args.cell:
        import sys
        cap, k, threshold = map(int, args.cell[:3])
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(HEADER)
        writer.writerows(grid_rows(cap, F(args.cell[3]), True, (k, threshold)))
        return
    counts = defaultdict(Counter)
    with args.output.open('wb') as target, gzip.GzipFile(filename='', mode='wb', fileobj=target,
                                                         compresslevel=5, mtime=0) as zipped:
        with TextIOWrapper(zipped, encoding='ascii', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(HEADER)
            for cap in args.caps:
                for prob in args.rates:
                    for row in grid_rows(cap, prob, args.exact):
                        writer.writerow(row)
                        for method, label in zip(METHODS, row[-len(METHODS):]):
                            counts[row[4], row[3], method][label] += 1
                            counts[row[4], 'all', method][label] += 1
                print(f'n={cap}: finished every k and r', flush=True)
    summary = args.output.with_suffix('').with_suffix('.summary.csv')
    with summary.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('score_model', 'p', 'method', 'valid_cells', 'improves', 'at_least_2x',
                         'at_least_3x', 'ties', 'worse', 'not_applicable'))
        for key, tally in sorted(counts.items()):
            double = tally['2x+'] + tally['3x+']
            writer.writerow((*key, sum(tally.values())-tally['NA'], double+tally['win'], double,
                             tally['3x+'], tally['tie'], tally['loss'], tally['NA']))


if __name__ == '__main__':
    main()