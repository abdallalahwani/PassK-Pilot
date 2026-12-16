"""Dependency-free pass@k evaluation with an online binary verifier.

The callback draw_batch(size) returns exactly size binary grades in generation
order. Use a fixed order within each batch, never the order in which jobs finish.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from operator import index


def _score(n, hits, k):
    if k > n - hits:
        return Fraction(1)
    return 1 - Fraction(comb(n - k, hits), comb(n, hits))


@dataclass(frozen=True)
class Transcript:
    n: int
    r: int
    t: int               # Time of the r-th success, or cap on a miss.
    hits: int            # Hits through time t, excluding overshoot.
    generated: int       # Charged attempts including the rest of the last batch.
    verified_hits: int   # Hits including the overshoot.

    def __post_init__(self):
        if not (1 <= self.r <= self.n and 0 <= self.hits <= min(self.r, self.t)
                and self.t <= self.generated <= self.n
                and (self.hits == self.r or self.t == self.n)
                and 0 <= self.verified_hits - self.hits <= self.generated - self.t):
            raise ValueError("inconsistent stopped transcript")

    def estimate(self, k):
        """Exact corrected score, including when the threshold hits at the cap."""
        if not 1 <= k <= self.n:
            raise ValueError("k must be in 1..n")
        if self.hits == self.r:
            return _score(self.t - 1, self.r - 1, k)
        return _score(self.n, self.hits, k)

    def prefix_advantages(self, k, baseline=1):
        """On-policy score weights in generation order; sum, do not average.

        The detached scalar baseline must be fixed before this group's draws.
        Each weight multiplies the score of one entire sampled completion.
        """
        weight = self.estimate(k) - baseline
        return (weight,) * self.t + (0,) * (self.generated - self.t)

    def curve(self):
        """All k=1..n as floats in linear time with constant auxiliary space."""
        n, c = (self.t - 1, self.r - 1) if self.hits == self.r else (self.n, self.hits)
        failure = 1.0
        for i in range(self.n):
            if i >= n - c:
                yield 1.0
            else:
                failure *= (n - c - i) / (n - i)
                yield 1.0 - failure

    def full_interval(self, k):
        """Exact possible full-bank scores using all observed grades, even overshoot."""
        if not 1 <= k <= self.n:
            raise ValueError("k must be in 1..n")
        lo = self.verified_hits
        return _score(self.n, lo, k), _score(self.n, lo + self.n - self.generated, k)


def evaluate(draw_batch, n=128, r=12, batch_size=1):
    """Draw only requested batches. Never charge beyond n or stop a batch early."""
    n, r, batch_size = map(index, (n, r, batch_size))
    if not (1 <= r <= n and batch_size >= 1):
        raise ValueError("need 1 <= r <= n and batch_size >= 1")
    hits = 0
    for start in range(0, n, batch_size):
        size = min(batch_size, n - start)
        grades = tuple(draw_batch(size))
        if len(grades) != size or any(x not in (0, 1) for x in grades):
            raise ValueError("the verifier must return one binary grade per attempt")
        for i, grade in enumerate(grades, start + 1):
            hits += int(grade)
            if hits == r:
                extra = sum(map(int, grades[i - start:]))
                return Transcript(n, r, i, r, start + size, r + extra)
    return Transcript(n, r, n, hits, n, hits)


def _orders(before, last, hits, threshold):
    """Placements of hits that did not stop at the preceding batch boundary."""
    return sum(comb(before, early) * comb(last, hits - early)
               for early in range(max(0, hits - last), min(before, hits, threshold - 1) + 1))


def _pivotal_weight(before, last, hits, threshold, k):
    """Conditional probability that a particular paid hit is pivotal in the first k."""
    if not hits or before + last < k:
        return Fraction(0)
    front = min(k, before)
    back = k - front
    remaining = before - front, last - back, hits - 1
    unique = (front * _orders(*remaining, threshold - 1)
              + back * _orders(*remaining, threshold))
    return Fraction(unique, hits * _orders(before, last, hits, threshold))


def evaluate_pkpo(draw_batch, n, k, r, batch_size=1):
    """Return (transcript, per-success advantage) for the on-policy Pass@k gradient.

    Retain the sampled completions in draw_batch. Multiply each paid success's
    sequence score by the returned weight and sum; failures have zero weight.
    The stopping design and k must be chosen before sampling this group.
    """
    n, k, r, batch_size = map(index, (n, k, r, batch_size))
    if not 1 <= k <= n or (r == 1 and batch_size < k):
        raise ValueError("need 1 <= k <= n; for pivotal credit use r >= 2 or batch_size >= k")
    rec = evaluate(draw_batch, n, r, batch_size)
    before = (rec.generated - 1) // batch_size * batch_size
    return rec, _pivotal_weight(before, rec.generated - before, rec.verified_hits, r, k)


def paired_gap(left, right, k):
    """Return (corrected gap, minimum full gap, maximum full gap), right minus left.

    Supply two equally sized sequences of transcripts in matching prompt order.
    """
    if not left or len(left) != len(right):
        raise ValueError("need matching nonempty sequences")
    point = lower = upper = Fraction(0)
    for a, b in zip(left, right):
        a_lo, a_hi = a.full_interval(k)
        b_lo, b_hi = b.full_interval(k)
        point += b.estimate(k) - a.estimate(k)
        lower += b_lo - a_hi
        upper += b_hi - a_lo
    return tuple(x / len(left) for x in (point, lower, upper))
