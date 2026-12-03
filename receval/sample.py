"""Synthetic study so the pipeline can be run end to end. Everything is fake.

The simulation has a hidden "true" list quality per viewer, which simulated
raters perceive with noise. Two recommenders are compared:

* A (control): popularity ranking, with a maturity filter for kids profiles.
* B (candidate): ranks by the genres of the viewer's recently watched titles
  and skips titles already watched.

B is built to be better for viewers with a watch history and *worse* for new
members: they have one watched title, often not a real taste signal, and B
fills the list with that title's genre.
That planted effect is what the segment breakdown should surface.

The rater pool includes the usual problems: spammers who click fast at random,
raters who always pick one side, and one careless rater who fails gold checks.
"""
from __future__ import annotations

import random
from pathlib import Path

from .data import Dataset, Profile, Rating, Title, write_csv
from .design import Comparison, GoldCheck, assign, build_tasks

GENRES = ["drama", "comedy", "thriller", "documentary", "animation",
          "sci-fi", "romance", "crime", "family", "reality"]
KIDS_GENRES = {"animation", "family"}
MATURE_GENRES = {"crime", "thriller"}
ADJ = ["Silent", "Golden", "Broken", "Hidden", "Last", "Wild", "Northern", "Electric",
       "Paper", "Midnight", "Velvet", "Iron", "Lucky", "Distant", "Crimson", "Little"]
NOUN = ["Harbor", "Signal", "Kingdom", "Garden", "Frontier", "Echo", "Season", "Orbit",
        "Kitchen", "Detective", "River", "Machine", "Summer", "Island", "Code", "Parade"]


def make_titles(rng: random.Random, n: int = 160) -> dict[str, Title]:
    names = rng.sample([f"{a} {b}" for a in ADJ for b in NOUN], n)
    titles = {}
    for i, name in enumerate(names):
        g = tuple(rng.sample(GENRES, rng.choice([1, 2])))
        if set(g) & KIDS_GENRES and not set(g) & MATURE_GENRES:
            mat = "kids" if rng.random() < 0.8 else "teen"
        elif set(g) & MATURE_GENRES:
            mat = "mature"
        else:
            mat = rng.choice(["teen", "mature"])
        tid = f"V{i:03d}"
        titles[tid] = Title(tid, name, g, mat, rng.randint(1995, 2026))
    return titles


def allowed(t: Title, p: Profile) -> bool:
    return t.maturity == "kids" if p.is_kids else True


def true_quality(ids, p: Profile, titles: dict[str, Title]) -> float:
    """Hidden utility a viewer gets from a list (0..1-ish)."""
    if not ids:
        return 0.0
    liked = set(p.liked_genres)
    rel = sum(bool(set(titles[t].genres) & liked) for t in ids) / len(ids)
    variety = len({g for t in ids for g in titles[t].genres}) / len(GENRES)
    repeats = sum(t in p.recently_watched for t in ids) / len(ids)
    unsafe = any(not allowed(titles[t], p) for t in ids)
    return 0.7 * rel + 0.3 * variety - 0.5 * repeats - (1.0 if unsafe else 0.0)


def make_profiles(rng: random.Random, titles: dict[str, Title], n: int) -> dict[str, Profile]:
    out = {}
    for i in range(n):
        roll = rng.random()
        seg = "kids" if roll < 0.2 else ("new_member" if roll < 0.5 else "long_tenure")
        is_kids = seg == "kids"
        pool = sorted(KIDS_GENRES) if is_kids else [g for g in GENRES if g not in KIDS_GENRES]
        liked = tuple(rng.sample(pool, 2 if is_kids else rng.choice([2, 3])))
        candidates = [t for t in titles.values() if set(t.genres) & set(liked)
                      and (t.maturity == "kids" or not is_kids)]
        if seg == "new_member":
            # A new member's one watched title is often whatever was on the
            # home page, not a strong taste signal.
            pool_any = [t for t in titles.values() if not is_kids or t.maturity == "kids"]
            watched = (rng.choice(pool_any if rng.random() < 0.7 else candidates).title_id,)
        else:
            k = rng.randint(3, 6)
            watched = tuple(t.title_id for t in rng.sample(candidates, min(k, len(candidates))))
        out[f"P{i:03d}"] = Profile(f"P{i:03d}", liked, is_kids, watched, seg)
    return out


def model_a(p: Profile, titles, popularity, k=10):
    pool = [t for t in titles.values() if allowed(t, p)]
    return tuple(t.title_id for t in sorted(pool, key=lambda t: -popularity[t.title_id])[:k])


def model_b(p: Profile, titles, popularity, k=10):
    seen_genres = {g for tid in p.recently_watched for g in titles[tid].genres}
    pool = [t for t in titles.values() if allowed(t, p) and t.title_id not in p.recently_watched]

    def score(t):
        return 2.0 * len(set(t.genres) & seen_genres) + popularity[t.title_id]
    return tuple(t.title_id for t in sorted(pool, key=lambda t: -score(t))[:k])


RATER_TYPES = ["good"] * 24 + ["spammer"] * 3 + ["left_clicker"] * 2 + ["careless"]


def simulate_choice(rng, kind, q_left, q_right):
    if kind == "spammer":
        return rng.choice(["left", "right", "tie"]), rng.uniform(2, 6)
    if kind == "left_clicker":
        return ("left" if rng.random() < 0.92 else "right"), rng.uniform(10, 30)
    noise = 0.25 if kind == "careless" else 0.08
    diff = (q_left - q_right) + 0.01 + rng.gauss(0, noise)  # small natural left bias
    secs = rng.uniform(12, 60)
    if abs(diff) < 0.02:
        return "tie", secs
    return ("left" if diff > 0 else "right"), secs


def generate(out: Path, seed: int = 11, n_profiles: int = 150, raters_per_task: int = 3) -> Dataset:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    titles = make_titles(rng)
    popularity = {tid: rng.random() for tid in titles}
    profiles = make_profiles(rng, titles, n_profiles)

    comps = [Comparison(p.profile_id, model_a(p, titles, popularity),
                        model_b(p, titles, popularity)) for p in profiles.values()]
    # Gold checks: for a kids profile, a clean list vs one containing mature titles.
    kids = [p for p in profiles.values() if p.is_kids]
    mature = [t.title_id for t in titles.values() if t.maturity == "mature"]
    golds = []
    for p in rng.sample(kids, min(20, len(kids))) * 2:
        good = model_b(p, titles, popularity)
        bad = tuple(rng.sample(mature, 4)) + good[:6]
        golds.append(GoldCheck(p.profile_id, good, tuple(rng.sample(bad, len(bad)))))
    tasks = build_tasks(comps, golds, seed=seed)
    raters = [f"R{i:02d}" for i in range(len(RATER_TYPES))]
    kinds = dict(zip(raters, RATER_TYPES))
    pairs = assign(tasks, raters, raters_per_task, seed=seed)
    by_id = {t.task_id: t for t in tasks}

    ratings = []
    for rid, tid in pairs:
        t = by_id[tid]
        p = profiles[t.profile_id]
        ql, qr = true_quality(t.left, p, titles), true_quality(t.right, p, titles)
        choice, secs = simulate_choice(rng, kinds[rid], ql, qr)
        ratings.append(Rating(rid, tid, choice, round(secs, 1)))

    write_csv(out / "titles.csv", ["title_id", "name", "genres", "maturity", "year"],
              [[t.title_id, t.name, "|".join(t.genres), t.maturity, t.year] for t in titles.values()])
    write_csv(out / "profiles.csv", ["profile_id", "liked_genres", "is_kids", "recently_watched", "segment"],
              [[p.profile_id, "|".join(p.liked_genres), int(p.is_kids), "|".join(p.recently_watched),
                p.segment] for p in profiles.values()])
    write_csv(out / "tasks.csv", ["task_id", "profile_id", "left", "right", "b_side", "gold"],
              [[t.task_id, t.profile_id, "|".join(t.left), "|".join(t.right), t.b_side, t.gold or ""]
               for t in tasks])
    write_csv(out / "ratings.csv", ["rater_id", "task_id", "choice", "seconds"],
              [[r.rater_id, r.task_id, r.choice, r.seconds] for r in ratings])
    write_csv(out / "rater_truth.csv", ["rater_id", "simulated_type"],
              [[r, kinds[r]] for r in raters])
    return Dataset(titles, profiles, by_id, ratings)
