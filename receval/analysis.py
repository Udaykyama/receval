"""Turn kept ratings into a decision: does the candidate model (B) win?

Every rating is first translated from screen position to model:
choice == b_side -> "B", the other side -> "A", tie -> "tie".

Win rate is computed per task first (the mean of that task's raters, with a
tie worth 0.5) and then averaged across tasks, so a task with five ratings
does not count more than a task with three. The confidence interval comes from
a bootstrap that resamples *tasks*, not individual ratings, because ratings of
the same task are not independent.
"""
from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass

from .agreement import krippendorff_alpha_nominal
from .data import Dataset

SCORE = {"B": 1.0, "tie": 0.5, "A": 0.0}


def to_model_label(choice: str, b_side: str) -> str:
    if choice == "tie":
        return "tie"
    return "B" if choice == b_side else "A"


@dataclass
class Result:
    n_tasks: int
    n_ratings: int
    win_rate: float          # P(B preferred), ties = 0.5
    ci_low: float
    ci_high: float
    majority: Counter        # task-level majority: B / A / tie / split
    alpha: float | None      # Krippendorff's alpha on model labels
    left_share: float | None  # share of non-tie votes for the left side

    @property
    def significant(self) -> bool:
        return self.ci_low > 0.5 or self.ci_high < 0.5


def task_labels(ds: Dataset, keep: set[str]) -> dict[str, list[str]]:
    """task_id -> model labels from kept raters, real (non-gold) tasks only."""
    out: dict[str, list[str]] = defaultdict(list)
    for r in ds.ratings:
        t = ds.tasks[r.task_id]
        if t.gold or r.rater_id not in keep:
            continue
        out[r.task_id].append(to_model_label(r.choice, t.b_side))
    return dict(out)


def majority_label(labels: list[str]) -> str:
    c = Counter(labels).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return "split"
    return c[0][0]


def bootstrap_ci(task_scores: list[float], n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(task_scores)
    means = sorted(statistics.fmean(rng.choices(task_scores, k=n)) for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[int((1 + level) / 2 * n_boot) - 1]
    return lo, hi


def analyse(ds: Dataset, keep: set[str], task_ids: set[str] | None = None,
            seed: int = 0) -> Result | None:
    labels = task_labels(ds, keep)
    if task_ids is not None:
        labels = {t: v for t, v in labels.items() if t in task_ids}
    if not labels:
        return None
    scores = [statistics.fmean(SCORE[l] for l in v) for v in labels.values()]
    lo, hi = bootstrap_ci(scores, seed=seed)
    sided = [r.choice for r in ds.ratings
             if r.rater_id in keep and r.task_id in labels and r.choice != "tie"]
    return Result(
        n_tasks=len(labels),
        n_ratings=sum(len(v) for v in labels.values()),
        win_rate=statistics.fmean(scores),
        ci_low=lo, ci_high=hi,
        majority=Counter(majority_label(v) for v in labels.values()),
        alpha=krippendorff_alpha_nominal(list(labels.values())),
        left_share=sided.count("left") / len(sided) if sided else None,
    )


def by_segment(ds: Dataset, keep: set[str]) -> dict[str, Result]:
    seg_tasks: dict[str, set[str]] = defaultdict(set)
    for t in ds.tasks.values():
        if not t.gold:
            seg_tasks[ds.profiles[t.profile_id].segment].add(t.task_id)
    out = {}
    for seg, ids in sorted(seg_tasks.items()):
        r = analyse(ds, keep, ids)
        if r:
            out[seg] = r
    return out
