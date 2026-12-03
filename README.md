# receval

A side-by-side **human evaluation pipeline for recommendation models**, from study design to a ship decision, plus a step that calibrates an **LLM judge (Claude)** against the human raters.

The question it answers: *raters compared the control model's recommendations (A) against a candidate model's (B) for the same viewers. Is B actually better, for whom, and can we trust the raters?*

```
design.py   build tasks: randomise left/right, mix in gold checks, assign k raters per task
raters.py   screen raters: gold accuracy, speed, position bias, agreement with others
analysis.py win rate with bootstrap CI, per-segment results, Krippendorff's alpha
judge.py    Claude as a judge, run in both orders; agreement with the human majority
sample.py   a seeded synthetic study with planted problems, to demo and test against
```

Standard library only for everything except the optional judge (`pip install anthropic`). 17 pytest tests.

## Quick start

```bash
python -m receval sample --out sample_data        # synthetic study (all fake)
python -m receval report --data sample_data       # prints the Markdown report
pip install pytest && python -m pytest

# Optional: LLM judge (needs credentials: `ant auth login` or ANTHROPIC_API_KEY)
pip install anthropic
python -m receval judge  --data sample_data --limit 40 --out judge.json
python -m receval report --data sample_data --judge judge.json
```

See [`sample_report.md`](sample_report.md) for the full output on the bundled study.

## Results on the synthetic study (seed 11)

150 viewer profiles, 40 gold checks, 30 raters, 3 ratings per task.

- **Overall: B is preferred.** Win rate 71.1% (95% CI 64.5-77.6%) from 25 kept raters.
- **But not for new members:** 42.4% (CI 29-55%), so no evidence B is better there. Long-tenure viewers 85.2%, kids 80.6%. The aggregate number hides a segment where the candidate should fall back to the control. This is the main finding the pipeline exists to catch.
- **Rater screening excluded 5 of 30 raters**: all 3 simulated spammers (4-second median, failed gold) and both simulated "always click left" raters (95% left, failed gold). No good rater was excluded.
- **Screening raised agreement** (Krippendorff's alpha) from 0.40 to 0.65.
- **Known miss:** one simulated "careless" rater passed screening. Their gold accuracy was fine because the gold checks are easy (a kids profile shown mature titles); only their low agreement with other raters (33%) gives them away. A real program would add harder gold items or review low-agreement raters by hand. The tool reports agreement but deliberately doesn't exclude on it, because a rater who disagrees with the crowd can be right.

The LLM judge was **not** run on the sample data (no API credentials in the build environment). Its logic is covered by tests with a fake client; the agreement numbers appear in the report once you run `judge`.

## How it works, and why

### Study design (`design.py`)

- **Position randomisation.** Raters (and LLMs) slightly favour whichever option is on the left. Each task puts B on a random side, recorded in `b_side`. Without this, position bias would land entirely on one model. The report still shows the leftover lean (56% of decisive votes went left in the sample), and randomisation is why it doesn't move the result.
- **Gold checks.** About 20% of tasks have an objectively right answer. They are the only quality signal that doesn't depend on other raters agreeing.
- **Replication and assignment.** Each task goes to 3 different raters, round-robin, so workload is even and nobody sees a task twice.

### Rater screening (`raters.py`)

| Signal | Rule | Catches |
|---|---|---|
| Gold accuracy | excluded under 80% (with at least 3 gold items) | random clickers, inattentive raters |
| Median seconds per task | excluded under 8s | people not reading the lists |
| Left/right share | excluded over 85% one side | straight-lining |
| Majority agreement (leave-one-out) | reported only | outliers, for manual review |

### Analysis (`analysis.py`)

- Each rating is translated from **screen side to model** (`left` + `b_side=left` means B).
- **Win rate** is the mean across tasks of each task's mean rating (B = 1, tie = 0.5, A = 0), so tasks with more ratings don't count more.
- **The 95% CI uses a bootstrap that resamples tasks**, not individual ratings, because three ratings of the same task aren't independent. Resampling ratings would give a falsely narrow interval.
- **Segments** repeat the analysis per viewer segment; "unclear" means the interval includes 50%.
- **Krippendorff's alpha** (nominal) is used for agreement instead of Fleiss' kappa because it handles a different number of raters per task, which happens as soon as raters are excluded.

### LLM judge (`judge.py`)

- Claude (`claude-opus-5-5`) gets the same profile and two lists a human sees, with a rubric (suitability, relevance, no repeats, variety). The answer is constrained to a JSON schema with structured outputs, so nothing is parsed from free text.
- **Every task is judged twice, with the order swapped.** If the two answers point at different models, the judge is reacting to position, so the task is recorded as a tie, and the report shows the consistency rate.
- **Calibration, not replacement.** The judge's verdict is compared with the human majority (accuracy and Cohen's kappa) on tasks humans already rated. Only after that does it make sense to use the judge to pre-screen candidates before spending rater budget.
- A refusal is recorded as a tie, and the request opts into Anthropic's server-side fallback.

## Inputs

| File | Columns |
|---|---|
| `titles.csv` | title_id, name, genres (`|`-separated), maturity (kids/teen/mature), year |
| `profiles.csv` | profile_id, liked_genres, is_kids, recently_watched, segment |
| `tasks.csv` | task_id, profile_id, left, right, b_side, gold |
| `ratings.csv` | rater_id, task_id, choice (left/right/tie), seconds |

`rater_truth.csv` in the sample data holds each simulated rater's hidden type. Only the tests read it, to check screening.

All data in this repo is synthetic.
