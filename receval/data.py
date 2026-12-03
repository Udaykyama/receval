"""Data model and CSV/JSON loading.

A *task* is one side-by-side comparison: a viewer profile and two ranked lists
of titles, one from the control model (A) and one from the candidate (B).
The lists are shown as "left" and "right"; which model is on which side is
randomised per task and recorded in ``b_side`` so position can be undone later.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Title:
    title_id: str
    name: str
    genres: tuple[str, ...]
    maturity: str  # kids | teen | mature
    year: int


@dataclass(frozen=True)
class Profile:
    profile_id: str
    liked_genres: tuple[str, ...]
    is_kids: bool
    recently_watched: tuple[str, ...]  # title_ids
    segment: str                       # e.g. "kids", "new_member", "long_tenure"


@dataclass(frozen=True)
class Task:
    task_id: str
    profile_id: str
    left: tuple[str, ...]   # title_ids in rank order
    right: tuple[str, ...]
    b_side: str             # "left" or "right": where the candidate model is
    gold: str | None = None  # for attention checks: the side that must win


@dataclass(frozen=True)
class Rating:
    rater_id: str
    task_id: str
    choice: str      # left | right | tie
    seconds: float


@dataclass
class Dataset:
    titles: dict[str, Title]
    profiles: dict[str, Profile]
    tasks: dict[str, Task]
    ratings: list[Rating] = field(default_factory=list)


def _split(s: str) -> tuple[str, ...]:
    return tuple(x for x in (s or "").split("|") if x)


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(d: Path) -> Dataset:
    titles = {r["title_id"]: Title(r["title_id"], r["name"], _split(r["genres"]),
                                   r["maturity"], int(r["year"]))
              for r in _rows(d / "titles.csv")}
    profiles = {r["profile_id"]: Profile(r["profile_id"], _split(r["liked_genres"]),
                                         r["is_kids"] == "1",
                                         _split(r["recently_watched"]), r["segment"])
                for r in _rows(d / "profiles.csv")}
    tasks = {r["task_id"]: Task(r["task_id"], r["profile_id"], _split(r["left"]),
                                _split(r["right"]), r["b_side"], r["gold"] or None)
             for r in _rows(d / "tasks.csv")}
    ratings = []
    if (d / "ratings.csv").exists():
        ratings = [Rating(r["rater_id"], r["task_id"], r["choice"], float(r["seconds"]))
                   for r in _rows(d / "ratings.csv")]
    return Dataset(titles, profiles, tasks, ratings)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load_judgments(path: Path) -> dict[str, str]:
    """task_id -> left | right | tie, as written by ``receval judge``."""
    with open(path) as f:
        return {k: v["choice"] for k, v in json.load(f).items()}
