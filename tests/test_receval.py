import json
from types import SimpleNamespace

import pytest

from receval import data as data_mod
from receval.agreement import krippendorff_alpha_nominal
from receval.analysis import analyse, bootstrap_ci, by_segment, majority_label, to_model_label
from receval.cli import main, report
from receval.data import Dataset, Profile, Rating, Task, Title
from receval.design import Comparison, GoldCheck, assign, build_tasks
from receval.judge import cohen_kappa, compare, judge_task
from receval.raters import kept_raters, screen
from receval.sample import generate


# ------------------------------------------------------------------ agreement

def test_alpha_perfect_and_undefined():
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b", "b"]]) == pytest.approx(1.0)
    assert krippendorff_alpha_nominal([["a", "a"], ["a", "a"]]) is None
    assert krippendorff_alpha_nominal([["a"]]) is None


def test_alpha_known_value():
    # Hand computed: units (a,a) (a,b) (b,b) -> coincidences a-a 2, a-b 1, b-a 1, b-b 2
    # n=6, Do = 2/6, De = 2*3*3/(6*5) = 0.6, alpha = 1 - (1/3)/0.6 = 0.4444
    assert krippendorff_alpha_nominal([["a", "a"], ["a", "b"], ["b", "b"]]) == pytest.approx(4 / 9)


def test_alpha_systematic_disagreement_is_negative():
    assert krippendorff_alpha_nominal([["a", "b"], ["b", "a"], ["a", "b"]]) < 0


# --------------------------------------------------------------------- design

def test_position_is_randomised_and_recorded():
    comps = [Comparison(f"P{i}", ("a",), ("b",)) for i in range(200)]
    tasks = build_tasks(comps, [], seed=1)
    sides = [t.b_side for t in tasks]
    assert 70 < sides.count("left") < 130
    for t in tasks:  # b_side really points at list B
        assert (t.left if t.b_side == "left" else t.right) == ("b",)


def test_gold_tasks_point_at_good_list():
    tasks = build_tasks([], [GoldCheck("P", ("good",), ("bad",))] * 10, seed=2)
    for t in tasks:
        assert (t.left if t.gold == "left" else t.right) == ("good",)


def test_assignment_even_and_no_repeats():
    tasks = build_tasks([Comparison(f"P{i}", ("a",), ("b",)) for i in range(30)], [])
    pairs = assign(tasks, [f"R{i}" for i in range(9)], 3)
    assert len(pairs) == 90
    assert len(set(pairs)) == 90  # nobody rates the same task twice
    per = {}
    for r, _ in pairs:
        per[r] = per.get(r, 0) + 1
    assert set(per.values()) == {10}
    with pytest.raises(ValueError):
        assign(tasks, ["R0"], 2)


# ------------------------------------------------------------------- analysis

def test_model_label_mapping():
    assert to_model_label("left", "left") == "B"
    assert to_model_label("right", "left") == "A"
    assert to_model_label("tie", "right") == "tie"
    assert majority_label(["B", "B", "A"]) == "B"
    assert majority_label(["B", "A"]) == "split"


def test_bootstrap_ci_brackets_mean():
    scores = [1.0] * 70 + [0.0] * 30
    lo, hi = bootstrap_ci(scores)
    assert lo < 0.7 < hi and hi - lo < 0.25


def _tiny(choices_by_task):
    """Build a dataset where each task's B side is 'left'."""
    titles = {"x": Title("x", "X", ("drama",), "teen", 2020)}
    profiles = {"P": Profile("P", ("drama",), False, (), "seg")}
    tasks, ratings = {}, []
    for tid, choices in choices_by_task.items():
        tasks[tid] = Task(tid, "P", ("x",), ("x",), "left")
        for i, c in enumerate(choices):
            ratings.append(Rating(f"R{i}", tid, c, 30))
    return Dataset(titles, profiles, tasks, ratings)


def test_win_rate_weights_tasks_equally_and_counts_ties_half():
    ds = _tiny({"T1": ["left", "left", "left", "left"], "T2": ["right", "tie"]})
    res = analyse(ds, {"R0", "R1", "R2", "R3"})
    # T1 score 1.0, T2 score 0.25 -> mean 0.625 (not 4.5/6 = 0.75 per rating)
    assert res.win_rate == pytest.approx(0.625)


# --------------------------------------------------------------------- raters

def test_screen_flags_spam_and_position_bias():
    titles = {"x": Title("x", "X", ("drama",), "teen", 2020)}
    profiles = {"P": Profile("P", ("drama",), False, (), "seg")}
    tasks, ratings = {}, []
    for i in range(20):
        g = f"G{i}"
        tasks[g] = Task(g, "P", ("x",), ("x",), "left", gold="left" if i % 2 else "right")
        ratings += [Rating("good", g, tasks[g].gold, 30),
                    Rating("fast", g, tasks[g].gold, 3),
                    Rating("lefty", g, "left", 30)]
    ds = Dataset(titles, profiles, tasks, ratings)
    by = {r.rater_id: r for r in screen(ds)}
    assert not by["good"].excluded
    assert any("median" in x for x in by["fast"].reasons)
    assert any("gold" in x for x in by["lefty"].reasons)
    assert any("left" in x for x in by["lefty"].reasons)


# ---------------------------------------------------------------------- judge

class FakeClient:
    """Stands in for anthropic.Anthropic(); answers from a function of the prompt."""

    def __init__(self, answer):
        self.calls = []
        self.answer = answer
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        prompt = kw["messages"][0]["content"]
        text = json.dumps({"reason": "test", "choice": self.answer(prompt)})
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=text)])


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    d = tmp_path_factory.mktemp("study")
    generate(d)
    return d


def test_judge_position_consistent_and_biased(sample):
    ds = data_mod.load(sample)
    t = next(t for t in ds.tasks.values() if not t.gold and t.left[0] not in t.right)
    # A judge that always says "first" is pure position bias: recorded as a tie.
    biased = judge_task(FakeClient(lambda p: "first"), ds, t)
    assert biased["consistent"] is False and biased["choice"] == "tie"
    # A judge that follows content (picks the list containing the task's left
    # first title) gives the same side both ways.
    marker = ds.titles[t.left[0]].name
    def by_content(prompt):
        first, second = prompt.split("Second list:")
        return "first" if marker in first.split("First list:")[1] else "second"
    good = judge_task(FakeClient(by_content), ds, t)
    assert good["consistent"] and good["choice"] == "left"


def test_judge_request_shape():
    c = FakeClient(lambda p: "tie")
    from receval.judge import ask
    assert ask(c, "hi") == "tie"
    kw = c.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"]["type"] == "json_schema"


def test_judge_refusal_counts_as_tie():
    from receval.judge import ask
    c = FakeClient(lambda p: "first")
    c.beta.messages.create = lambda **kw: SimpleNamespace(stop_reason="refusal", content=[])
    assert ask(c, "x") == "tie"


def test_compare_and_kappa():
    assert cohen_kappa([("B", "B"), ("A", "A")]) == pytest.approx(1.0)
    ag = compare({"t1": "B", "t2": "A", "t3": "B"}, {"t1": "B", "t2": "B", "t3": "split"})
    assert ag.n == 2 and ag.accuracy == 0.5


# ------------------------------------------------- end to end on sample study

def test_sample_study_findings(sample):
    ds = data_mod.load(sample)
    reps = screen(ds)
    truth = dict(l.strip().split(",") for l in (sample / "rater_truth.csv").read_text().splitlines()[1:])
    excluded = {r.rater_id for r in reps if r.excluded}
    # Every spammer and every left-clicker is caught; no good rater is excluded.
    assert {r for r, k in truth.items() if k in ("spammer", "left_clicker")} <= excluded
    assert not {r for r, k in truth.items() if k == "good"} & excluded

    keep = kept_raters(reps)
    res = analyse(ds, keep)
    assert res.ci_low > 0.5                                   # B wins overall
    segs = by_segment(ds, keep)
    assert segs["long_tenure"].ci_low > 0.5
    assert segs["new_member"].ci_low < 0.5                    # but not for new members
    assert res.alpha > analyse(ds, {r.rater_id for r in reps}).alpha  # screening helps


def test_cli_report(sample, tmp_path):
    out = tmp_path / "r.md"
    assert main(["report", "--data", str(sample), "--out", str(out)]) == 0
    text = out.read_text()
    assert "By segment" in text and "Rater screening" in text


def test_report_with_judge_file(sample, tmp_path):
    ds = data_mod.load(sample)
    real = [t for t in ds.tasks.values() if not t.gold][:10]
    js = {t.task_id: {"choice": t.b_side, "consistent": True} for t in real}
    p = tmp_path / "judge.json"
    p.write_text(json.dumps(js))
    assert "LLM judge vs human majority" in report(ds, p)
