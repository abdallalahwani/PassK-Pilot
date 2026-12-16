"""Exact certificates for stopped pass@k. Uses only the Python standard library.

Run python certify.py to rebuild the archived comparison. Fractions are converted
to floats only for display. Times count generated answers, including overshoot.
"""
import csv
import json
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


@lru_cache(maxsize=100_000)
def q(n, c, k):
    """Finite-bank miss probability. k>n denotes a prefix with a known hit."""
    if not (0 <= c <= n and k >= 1):
        raise ValueError("need 0 <= c <= n and k >= 1")
    return F(comb(n - c, k), comb(n, k)) if k <= n - c else F(0)


def paired_extrema(n, r, k):
    """Attainable maxima of G-U, U-G, and a witness hit time for the latter."""
    over = q(n, r, k)
    under, witness = max(
        (q(t - 1, r - 1, k) - q(n, n - t + r, k), t)
        for t in range(r, n + 1)
    )
    return over, under, witness


def bank_range(n, r, k, counts):
    """Minimum stopped mean, full mean, maximum stopped mean over all orders."""
    full = low = high = F(0)
    for c, freq in counts.items():
        miss = q(n, c, k)
        full += freq * (1 - miss)
        low += freq * (1 - (q(n - c + r - 1, r - 1, k) if c >= r else miss))
        high += freq * (1 if c >= r else 1 - miss)
    return tuple(x / sum(counts.values()) for x in (low, full, high))


def cost(n, r, c):
    return F(n) if c < r else F((n + 1) * r, c + 1)


def time_weights(n, r, c):
    """Numbers of binary banks for each charged length, including cap misses."""
    if c < r:
        return {n: comb(n, c)}
    return {t: comb(t - 1, r - 1) * comb(n - t, c - r)
            for t in range(r, n - c + r + 1)}


def batch_cost(n, r, counts, batch):
    return sum(F(freq * sum(min(n, (t + batch - 1) // batch * batch) * ways
                            for t, ways in time_weights(n, r, c).items()), comb(n, c))
               for c, freq in counts.items())


def cost_tail(n, r, counts, budget, z=F(26, 25)):
    """Upper bound P(total >= budget) for independent uniform orderings.

    Apply Markov to z**total. Multiply integer numerators and denominators
    separately. No floating-point optimization or rounding is needed.
    """
    if z <= 1:
        raise ValueError("z must exceed one")
    a, b = z.numerator, z.denominator
    powers = [a**t * b**(n - t) for t in range(n + 1)]
    top, bottom = b**budget, a**budget
    for c, freq in counts.items():
        moment = sum(ways * powers[t] for t, ways in time_weights(n, r, c).items())
        top *= moment**freq
        bottom *= (comb(n, c) * b**n)**freq
    # Round only upwards to avoid reducing a multi-million-bit rational.
    scale = 10**20
    return min(F(1), F((top * scale + bottom - 1) // bottom, scale))


def prefix_mass(n, t, j, c):
    """Probability of j hits after t draws under a fixed total of c."""
    if not j <= c <= j + n - t:
        return F(0)
    return F(comb(t, j) * comb(n - t, c - j), comb(n, c))


def stopped_fraction(n, t, j, L, e):
    """Upper bound on P(already stopped | X_t=j) for two policy classes.

    The first bound is attainable via interval midpoints. The second also
    requires bounded conditional unbiasedness at L. See Theory.md.
    """
    if any(q(n, j, k) - q(n, j + n - t, k) > 2 * e for k in range(L, n + 1)):
        return F(0), F(0)
    delta = q(n, j, L) - e
    if delta <= 0:
        return F(1), F(1)
    # Divide E[1-score | C=c] by delta * P(X_t=j | C=c).
    # comb(n,c) cancels. The stopped fraction must work for every c.
    cap = min(F(comb(n - L, c), comb(t, j) * comb(n - t, c - j)) / delta
              for c in range(j, j + n - t + 1))
    return F(1), min(F(1), cap)


def lower_bounds(n, L, e):
    """Return two expected-work lower bounds indexed by the hidden total."""
    if not (1 <= L <= n and e >= 0):
        raise ValueError("need 1 <= L <= n and e >= 0")
    midpoint = [F(0)] * (n + 1)
    unbiased = [F(0)] * (n + 1)
    for t in range(n):
        for j in range(t + 1):
            # This and all higher counts pass the width test and have delta<=0.
            if q(n, j, L) <= e:
                break
            free, bounded = stopped_fraction(n, t, j, L, e)
            for c in range(j, j + n - t + 1):
                mass = prefix_mass(n, t, j, c)
                midpoint[c] += mass * (1 - free)
                unbiased[c] += mass * (1 - bounded)
    return midpoint, unbiased


def write_rows(name, columns, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns.split())
        for row in rows:
            w.writerow([float(v) if isinstance(v, F) else v for v in row])



@lru_cache(maxsize=4096)
def inclusion(n, r, others, batch):
    """Inclusion probability of one tagged response with 'others' other hits."""
    if others < r:
        return F(1)
    if batch == 1:
        return F(r, others + 1)
    probability = F(0)
    for start in range(0, n, batch):
        # Conditional on the tagged item landing in this block, the preceding
        # blocks form a uniform subset of the other n-1 attempts.
        size = min(n - start, batch)
        probability += F(size, n) * sum(prefix_mass(n-1, start, j, others)
                                        for j in range(min(start + 1, r)))
    return probability


def token_report(panels):
    totals = json.loads((ROOT / "data" / "token_totals.json").read_text())
    rows = []
    for name, lengths in totals.items():
        n, r, counts = panels[name]["n"], 10, panels[name]["c"]
        assert n == 64 and len(counts) == len(lengths) == 200
        full = sum(a + b for a, b in lengths)
        for batch in (1, 8, 16, 64):
            draws = tokens = F(0)
            for c, (success, failure) in zip(counts, lengths):
                ps = inclusion(n, r, c - 1, batch) if c else F(0)
                pf = inclusion(n, r, c, batch) if c < n else F(0)
                draws += c * ps + (n - c) * pf
                tokens += success * ps + failure * pf
            assert draws == batch_cost(n, r, Counter(counts), batch)
            rows.append((name, n, r, batch, full, tokens, 1-tokens/full, draws,
                         1-draws/(len(counts)*n)))
    write_rows("token_costs.csv", "panel n hits batch full_output_tokens "
               "expected_output_tokens fraction_tokens_saved expected_draws fraction_draws_saved", rows)


def main():
    n, r, L, e = 128, 12, 61, F(1, 2000)
    panels = json.loads((ROOT / "data" / "counts.json").read_text())
    a, b = (panels[name] for name in ("Distill", "DeepScaleR"))
    assert a["n"] == b["n"] == n and len(a["c"]) == len(b["c"]) == 1060
    left, right = Counter(a["c"]), Counter(b["c"])
    counts = left + right
    OUT.mkdir(exist_ok=True)
    token_report(panels)
    rows, safe = [], []
    for k in range(1, n + 1):
        over, under, witness = paired_extrema(n, r, k)
        lo_a, full_a, hi_a = bank_range(n, r, k, left)
        lo_b, full_b, hi_b = bank_range(n, r, k, right)
        lo, full, hi = lo_b - hi_a, full_b - full_a, hi_b - lo_a
        err = max(full - lo, hi - full)
        assert lo <= full <= hi and err <= over + under
        same = lo > 0 or hi < 0
        if same:
            safe.append(k)
        rows.append((k, 100 * over, 100 * under, witness, 100 * (over + under),
                     100 * lo, 100 * full, 100 * hi, 100 * err, int(same)))
    write_rows("certificates.csv",
               "k over_pp under_pp under_hit_time paired_worst_pp archive_low_pp "
               "archive_full_pp archive_high_pp archive_worst_pp sign_safe", rows)
    region = rows[L - 1:]
    sharp = max(row[4] for row in region)
    archive = max(row[8] for row in region)
    assert max(max(row[1:3]) for row in region) <= 100 * e
    assert sharp < F(60, 1000) and archive < F(1663, 10**6)
    assert safe == list(range(30, n + 1))
    print(f"Sharp paired error at k={L}..{n}: {float(sharp):.10f} pp")
    print(f"Fixed-count error there: {float(archive):.10f} pp")
    print(f"All-order sign preservation: k={safe[0]}..{safe[-1]} ({len(safe)} budgets)")
    print(f"Full gap at k=21,22: {float(rows[20][6]):.8f}, {float(rows[21][6]):.8f} pp")

    midpoint, unbiased = lower_bounds(n, L, e)
    actual = [cost(n, r, c) for c in range(n + 1)]
    assert all(0 < x <= y <= z for x, y, z in zip(midpoint, unbiased, actual))
    write_rows("cost_bounds.csv", "c frequency midpoint_optimum bounded_unbiased_lower "
               "expected_draws ratio_to_midpoint ratio_to_unbiased_lower",
               ((c, counts[c], x, y, z, z / x, z / y)
                for c, (x, y, z) in enumerate(zip(midpoint, unbiased, actual))))
    def total(values):
        return sum(values[c] * freq for c, freq in counts.items())

    expected, free, bounded = map(total, (actual, midpoint, unbiased))
    assert expected / bounded < F(10035, 10000)
    print(f"Expected generations: {float(expected):.8f} / {n * sum(counts.values())}")
    print(f"Accuracy-only optimum: {float(free):.8f}, excess {float(expected/free-1):.6%}")
    print(f"Bounded unbiased lower bound: {float(bounded):.8f}, excess at most "
          f"{float(expected/bounded-1):.6%}")
    for label, values in [("accuracy-only", midpoint), ("bounded unbiased", unbiased)]:
        ratio, c = max((z / x, c) for c, (z, x) in enumerate(zip(actual, values)))
        print(f"Worst {label} ratio across counts: {float(ratio):.9f} at C={c}")

    full_cost = n * sum(counts.values())
    batches = [(b, batch_cost(n, r, counts, b)) for b in [1, 2, 4, 8, 16, 32, 64, 128]]
    assert batches[0][1] == expected
    write_rows("batches.csv", "batch expected_generations fraction_saved",
               ((b, work, 1 - work / full_cost) for b, work in batches))
    boundary = full_cost // 3 + 1
    tail = cost_tail(n, r, counts, boundary)
    assert tail < F(16, 10**10)
    print(f"P(generations >= {boundary}) <= {float(tail):.12g} under independent shuffles")

    frontier = []
    for h in range(1, 25):
        errors = [paired_extrema(n, h, k) for k in range(L, n + 1)]
        item = max(max(pair[:2]) for pair in errors)
        paired = max(x + y for x, y, _ in errors)
        work = sum(cost(n, h, c) * freq for c, freq in counts.items())
        frontier.append((h, work, 1 - work / full_cost, 100 * item, 100 * paired, int(item <= e)))
    assert next(row[0] for row in frontier if row[-1]) == r
    write_rows("thresholds.csv", "hits expected_generations fraction_saved "
               "item_worst_pp paired_worst_pp meets_item_tolerance", frontier)


if __name__ == "__main__":
    main()
