"""Inter-rater agreement: Krippendorff's alpha for nominal labels.

Chosen over Fleiss' kappa because it handles what real rating data looks like:
a different number of raters per task (some ratings get dropped when a rater
is excluded) and tasks rated by only one person (ignored, as they carry no
agreement information).

alpha = 1 - observed disagreement / expected disagreement

1.0 is perfect agreement, 0 is what random labelling would give. A common
rule of thumb is >= 0.667 for tentative conclusions and >= 0.8 for firm ones.
For subjective "which list is better" judgements, values around 0.3-0.6 are
normal; that is a reason to collect several ratings per task, not a bug.
"""
from __future__ import annotations

from collections import Counter


def krippendorff_alpha_nominal(units: list[list[str]]) -> float | None:
    """``units`` is one list of labels per task. Returns None if undefined."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    # Coincidence matrix o[c][k]: pairs of values within the same unit,
    # each unit weighted by 1 / (m_u - 1).
    o: Counter = Counter()
    for u in units:
        m = len(u)
        counts = Counter(u)
        for c in counts:
            for k in counts:
                pairs = counts[c] * (counts[k] - (1 if c == k else 0))
                o[(c, k)] += pairs / (m - 1)
    n_c: Counter = Counter()
    for (c, _k), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return None
    d_o = sum(v for (c, k), v in o.items() if c != k) / n
    d_e = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n * (n - 1))
    if d_e == 0:
        return None  # everyone used one label: agreement is undefined
    return 1 - d_o / d_e
