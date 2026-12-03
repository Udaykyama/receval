"""Rater quality screening.

Before counting anyone's votes, check each rater on four signals:

* gold accuracy: share of attention-check tasks answered correctly. This is
  the only signal that does not depend on other raters.
* speed: median seconds per task. Comparing two lists of ten titles takes time;
  a median of a few seconds means the rater is not reading.
* position bias: share of non-tie answers that picked "left". Positions are
  randomised, so an honest rater should be near 50%.
* majority agreement: how often the rater matches the majority of the *other*
  raters on the same task (leave-one-out, so a rater does not vote for
  themselves).

A rater is excluded if they fail gold accuracy, are too fast, or are extremely
position biased. Majority agreement is reported but not used to exclude,
because a rater who disagrees with the crowd can be right.
"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass

from .data import Dataset


@dataclass
class RaterReport:
    rater_id: str
    n_tasks: int
    gold_n: int
    gold_accuracy: float | None
    median_seconds: float
    left_share: float | None
    majority_agreement: float | None
    reasons: list[str]

    @property
    def excluded(self) -> bool:
        return bool(self.reasons)


@dataclass
class ScreenConfig:
    min_gold_accuracy: float = 0.80
    min_gold_items: int = 3
    min_median_seconds: float = 8.0
    max_position_share: float = 0.85  # either side


def screen(ds: Dataset, cfg: ScreenConfig = ScreenConfig()) -> list[RaterReport]:
    by_rater = defaultdict(list)
    by_task = defaultdict(list)
    for r in ds.ratings:
        by_rater[r.rater_id].append(r)
        by_task[r.task_id].append(r)

    reports = []
    for rid, rs in sorted(by_rater.items()):
        gold = [r for r in rs if ds.tasks[r.task_id].gold]
        gold_acc = (sum(r.choice == ds.tasks[r.task_id].gold for r in gold) / len(gold)
                    if gold else None)
        med = statistics.median(r.seconds for r in rs)
        sided = [r.choice for r in rs if r.choice != "tie"]
        left = sided.count("left") / len(sided) if sided else None

        agree = total = 0
        for r in rs:
            if ds.tasks[r.task_id].gold:
                continue
            others = Counter(o.choice for o in by_task[r.task_id] if o.rater_id != rid)
            if not others:
                continue
            top, n = others.most_common(1)[0]
            if list(others.values()).count(n) > 1:
                continue  # others are split; no majority to agree with
            total += 1
            agree += r.choice == top
        maj = agree / total if total else None

        reasons = []
        if gold_acc is not None and len(gold) >= cfg.min_gold_items and gold_acc < cfg.min_gold_accuracy:
            reasons.append(f"gold accuracy {gold_acc:.0%}")
        if med < cfg.min_median_seconds:
            reasons.append(f"median {med:.0f}s per task")
        if left is not None and len(sided) >= 10 and max(left, 1 - left) > cfg.max_position_share:
            reasons.append(f"picked {'left' if left > 0.5 else 'right'} {max(left, 1-left):.0%} of the time")
        reports.append(RaterReport(rid, len(rs), len(gold), gold_acc, med, left, maj, reasons))
    return reports


def kept_raters(reports: list[RaterReport]) -> set[str]:
    return {r.rater_id for r in reports if not r.excluded}
