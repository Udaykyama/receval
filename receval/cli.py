"""Command line entry point.

    python -m receval sample  --out sample_data        # synthetic study
    python -m receval report  --data sample_data       # rater screening + results
    python -m receval judge   --data sample_data --limit 40 --out judge.json
    python -m receval report  --data sample_data --judge judge.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data as data_mod
from .analysis import analyse, by_segment, majority_label, task_labels, to_model_label
from .judge import compare, judge_task
from .raters import kept_raters, screen
from .sample import generate


def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def _f(x, fmt=".2f"):
    return "n/a" if x is None else format(x, fmt)


def report(ds, judge_path: Path | None = None) -> str:
    reps = screen(ds)
    keep = kept_raters(reps)
    everyone = {r.rater_id for r in reps}
    out = ["# Side-by-side evaluation: candidate (B) vs control (A)", ""]

    res = analyse(ds, keep)
    raw = analyse(ds, everyone)
    verdict = ("B is preferred" if res.ci_low > 0.5 else
               "A is preferred" if res.ci_high < 0.5 else "No significant difference")
    out += ["## Result", "",
            f"**{verdict}.** B win rate {res.win_rate:.1%} (95% CI {res.ci_low:.1%}-{res.ci_high:.1%}) "
            f"over {res.n_tasks} tasks and {res.n_ratings} ratings from {len(keep)} kept raters. "
            f"Ties count as half a win.", "",
            f"Task-level majority: B {res.majority['B']}, A {res.majority['A']}, "
            f"tie {res.majority['tie']}, split {res.majority['split']}.", "",
            f"Inter-rater agreement (Krippendorff's alpha, model labels): {_f(res.alpha)} "
            f"after screening, {_f(raw.alpha)} before.", "",
            f"Position check: {_pct(res.left_share)} of decisive votes went to the left side "
            f"(50% expected; before screening {_pct(raw.left_share)}).", "",
            f"Without rater screening the win rate would read {raw.win_rate:.1%} "
            f"(CI {raw.ci_low:.1%}-{raw.ci_high:.1%}).", ""]

    out += ["## By segment", "",
            "| Segment | Tasks | B win rate | 95% CI | Verdict |", "|---|---:|---:|---:|---|"]
    for seg, r in by_segment(ds, keep).items():
        v = "B better" if r.ci_low > 0.5 else "A better" if r.ci_high < 0.5 else "unclear"
        out.append(f"| {seg} | {r.n_tasks} | {r.win_rate:.1%} | {r.ci_low:.0%}-{r.ci_high:.0%} | {v} |")
    out.append("")

    out += ["## Rater screening", "",
            f"{len(everyone) - len(keep)} of {len(everyone)} raters excluded.", "",
            "| Rater | Tasks | Gold acc. | Median s | Left share | Majority agree | Excluded because |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(reps, key=lambda r: (not r.excluded, r.rater_id)):
        out.append(f"| {r.rater_id} | {r.n_tasks} | {_pct(r.gold_accuracy)} ({r.gold_n}) | "
                   f"{r.median_seconds:.0f} | {_pct(r.left_share)} | {_pct(r.majority_agreement)} | "
                   f"{'; '.join(r.reasons)} |")
    out.append("")

    if judge_path:
        with open(judge_path) as f:
            js = json.load(f)
        jl = {t: to_model_label(v["choice"], ds.tasks[t].b_side) for t, v in js.items()}
        hm = {t: majority_label(v) for t, v in task_labels(ds, keep).items()}
        ag = compare(jl, hm, {t: v["consistent"] for t, v in js.items()})
        out += ["## LLM judge vs human majority", ""]
        if ag:
            out += [f"{ag.n} tasks with a human majority. Judge matched it on {ag.accuracy:.0%} "
                    f"(Cohen's kappa {_f(ag.kappa)}). The judge gave the same answer in both "
                    f"orders on {_pct(ag.position_consistency)} of tasks.", ""]
        else:
            out += ["No overlapping tasks.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="receval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", type=Path, default=Path("sample_data"))
    s.add_argument("--seed", type=int, default=11)
    r = sub.add_parser("report")
    r.add_argument("--data", type=Path, default=Path("sample_data"))
    r.add_argument("--judge", type=Path)
    r.add_argument("--out", type=Path)
    j = sub.add_parser("judge", help="run the Claude judge on real (non-gold) tasks")
    j.add_argument("--data", type=Path, default=Path("sample_data"))
    j.add_argument("--limit", type=int, default=40)
    j.add_argument("--out", type=Path, default=Path("judge.json"))
    a = p.parse_args(argv)

    if a.cmd == "sample":
        generate(a.out, a.seed)
        print(f"wrote {a.out}/")
        return 0
    ds = data_mod.load(a.data)
    if a.cmd == "report":
        text = report(ds, a.judge)
        if a.out:
            a.out.write_text(text)
            print(f"wrote {a.out}")
        else:
            sys.stdout.write(text)
        return 0
    import anthropic  # only needed for this command
    client = anthropic.Anthropic()
    tasks = [t for t in sorted(ds.tasks.values(), key=lambda t: t.task_id) if not t.gold][:a.limit]
    results = {}
    for i, t in enumerate(tasks, 1):
        results[t.task_id] = judge_task(client, ds, t)
        print(f"[{i}/{len(tasks)}] {t.task_id}: {results[t.task_id]['choice']}", file=sys.stderr)
    a.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
