"""Study design: turn (profile, list A, list B) comparisons into rater tasks.

Three choices here protect the result from known rater biases:

* Position is randomised per task (seeded, so it is reproducible). Raters
  favour the left option slightly; without randomisation that bias would land
  entirely on one model.
* Gold (attention-check) tasks are mixed in at ``gold_rate``. Each one has an
  objectively right answer, which is how rater quality is measured without
  trusting raters' agreement with each other.
* Each task goes to ``raters_per_task`` different raters, assigned round-robin
  so workload is even and no rater sees the same task twice.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .data import Task


@dataclass(frozen=True)
class Comparison:
    profile_id: str
    list_a: tuple[str, ...]  # control
    list_b: tuple[str, ...]  # candidate


@dataclass(frozen=True)
class GoldCheck:
    profile_id: str
    good: tuple[str, ...]
    bad: tuple[str, ...]


def build_tasks(comparisons: list[Comparison], golds: list[GoldCheck],
                seed: int = 0) -> list[Task]:
    rng = random.Random(seed)
    tasks: list[Task] = []
    for i, c in enumerate(comparisons):
        if rng.random() < 0.5:
            tasks.append(Task(f"T{i:04d}", c.profile_id, c.list_b, c.list_a, "left"))
        else:
            tasks.append(Task(f"T{i:04d}", c.profile_id, c.list_a, c.list_b, "right"))
    for j, g in enumerate(golds):
        # b_side has no meaning for gold tasks; it marks the good side so that
        # the same code paths work, and `gold` holds the required answer.
        if rng.random() < 0.5:
            tasks.append(Task(f"G{j:04d}", g.profile_id, g.good, g.bad, "left", "left"))
        else:
            tasks.append(Task(f"G{j:04d}", g.profile_id, g.bad, g.good, "right", "right"))
    rng.shuffle(tasks)  # so gold tasks are not all at the end of the queue
    return tasks


def assign(tasks: list[Task], raters: list[str], raters_per_task: int,
           seed: int = 0) -> list[tuple[str, str]]:
    """(rater_id, task_id) pairs. Round-robin over a shuffled rater list."""
    if raters_per_task > len(raters):
        raise ValueError("raters_per_task cannot exceed the number of raters")
    rng = random.Random(seed)
    order = raters[:]
    rng.shuffle(order)
    out = []
    k = 0
    for t in tasks:
        for r in range(raters_per_task):
            out.append((order[(k + r) % len(order)], t.task_id))
        k += raters_per_task
    return out
