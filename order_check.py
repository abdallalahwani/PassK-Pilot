"""Use through prepare.py --ordered. Stored array order need not be chronological."""
from itertools import islice
from math import comb

import numpy as np

from certify import OUT, write_rows
from stopped import evaluate


def replay(name, outcomes, lengths):
    m, n = outcomes.shape
    designs = {64: [(32, 10)], 10000: [(1000, 67), (100, 666)]}
    for L, r in designs[n]:
        total = charged_tokens = 0
        mean_error = np.zeros(n)
        worst = 0.
        limit = comb(n-r, L) / comb(n-1, L)
        for i, row in enumerate(outcomes):
            it = iter(row)
            rec = evaluate(lambda size: islice(it, size), n, r, batch_size=1)
            total += rec.t
            if lengths is not None:
                charged_tokens += int(lengths[i, :rec.t].sum())
            c = int(row.sum())
            full = np.ones(n)
            draws = np.arange(n-c)
            full[:n-c] -= np.cumprod((n-c-draws) / (n-draws))
            error = np.fromiter(rec.curve(), dtype=float, count=n) - full
            mean_error += error / m
            worst = max(worst, np.max(np.abs(error[L-1:])))
        assert worst <= limit + 1e-12
        yield (name, n, m, L, r, total, 1-total/(n*m), 100*mean_error[0],
               100*np.abs(mean_error).max(), 100*np.abs(mean_error[L-1:]).max(),
               100*worst, 100*limit, charged_tokens if lengths is not None else "")


def write_audit(rows):
    OUT.mkdir(exist_ok=True)
    write_rows("stored_order.csv",
               "panel n items k_min r draws fraction_saved pass1_error_pp "
               "worst_mean_error_pp high_worst_mean_error_pp high_worst_item_error_pp "
               "simple_item_bound_pp output_tokens", rows)
    print("Checked", len(rows), "panel/design combinations in stored array order")
