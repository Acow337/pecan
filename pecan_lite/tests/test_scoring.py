import ast
import subprocess
import unittest
from collections import defaultdict
from datetime import date
from pathlib import Path

from pecan_lite.oolong import (
    comparison_phrases,
    gold_answers,
    label_set,
    parse_length,
    score_lenient,
    score_official,
    select,
)

REPO = Path(__file__).resolve().parents[2]
LABEL, COMPARISON, NUMERIC, USER, DATE, MONTH_YEAR = (
    f"ANSWER_TYPE.{t}" for t in ("LABEL", "COMPARISON", "NUMERIC", "USER", "DATE", "MONTH_YEAR")
)


class OfficialScorer(unittest.TestCase):
    def test_label_is_exact_and_case_sensitive(self):
        self.assertEqual(score_official("Label: spam", "['spam']", LABEL), 1.0)
        self.assertEqual(score_official("Answer: **[spam]**", "['spam']", LABEL), 1.0)
        self.assertEqual(score_official("Label: Spam", "['spam']", LABEL), 0.0)
        self.assertEqual(score_official("Label: 'spam'", "['spam']", LABEL), 0.0)

    def test_only_the_first_tied_gold_counts(self):
        self.assertEqual(score_official("Label: a", "['a', 'b']", LABEL), 1.0)
        self.assertEqual(score_official("Label: b", "['a', 'b']", LABEL), 0.0)

    def test_numeric_partial_credit(self):
        self.assertEqual(score_official("Answer: 4", "[4]", NUMERIC), 1.0)
        self.assertAlmostEqual(score_official("Answer: 6", "[4]", NUMERIC), 0.5625)
        self.assertEqual(score_official("Answer: 4 items", "[4]", NUMERIC), 0.0)
        self.assertEqual(score_official("four", "[4]", NUMERIC), 0.0)

    def test_comparison(self):
        gold = "['less common than']"
        self.assertEqual(score_official("Answer: ham is less common than spam", gold, COMPARISON), 1.0)
        self.assertEqual(score_official("Answer: less common", gold, COMPARISON), 1.0)
        self.assertEqual(score_official("Answer: ham is more common than spam", gold, COMPARISON), 0.0)

    def test_dates_and_months(self):
        gold = "[datetime.date(2023, 10, 21)]"
        self.assertEqual(score_official("Date: 10/21/2023", gold, DATE), 1.0)
        self.assertEqual(score_official("Date: 10/22/2023", gold, DATE), 0.0)
        self.assertEqual(score_official("Answer: October 2022", "['October 2022']", MONTH_YEAR), 1.0)
        self.assertEqual(score_official("Answer: october 2022", "['October 2022']", MONTH_YEAR), 0.0)

    def test_user_and_empty(self):
        self.assertEqual(score_official("User: 44106", "[44106]", USER), 1.0)
        self.assertEqual(score_official("User: 44107", "[44106]", USER), 0.0)
        self.assertEqual(score_official(None, "[4]", NUMERIC), 0.0)
        self.assertEqual(score_official("", "[4]", NUMERIC), 0.0)


class LenientScorer(unittest.TestCase):
    Q_FORMAL = "Which label is the most common? ... where answer is one of the labels: formal, informal."

    def test_label_found_inside_the_answer_case_insensitive(self):
        self.assertEqual(score_lenient("The most common is Label: FORMAL", "['formal']", LABEL, self.Q_FORMAL), 1.0)
        self.assertEqual(score_lenient("Label: informal", "['informal']", LABEL, self.Q_FORMAL), 1.0)
        self.assertEqual(score_lenient("Label: informal", "['formal']", LABEL, self.Q_FORMAL), 0.0)

    def test_comparison_uses_the_phrases_the_question_allows(self):
        q = "... Give your final answer in the form 'Answer: [X]', where [X] is 'more common', 'less common', or 'the same frequency'."
        self.assertEqual(comparison_phrases(q), ["more common", "less common", "the same frequency"])
        self.assertEqual(score_lenient("Answer: the same frequency", "['the same frequency']", COMPARISON, q), 1.0)
        self.assertEqual(score_lenient("Answer: X is less common than Y", "['more common than']", COMPARISON, ""), 0.0)

    def test_numbers_dates_months(self):
        self.assertAlmostEqual(score_lenient("Answer: 5 records", "[4]", NUMERIC), 0.75)
        self.assertEqual(score_lenient("User: 44106", "[44106]", USER), 1.0)
        self.assertEqual(score_lenient("Date: 2023-10-21", "[datetime.date(2023, 10, 21)]", DATE), 1.0)
        self.assertEqual(score_lenient("Most often on Oct 21, 2023", "[datetime.date(2023, 10, 21)]", DATE), 1.0)
        self.assertEqual(score_lenient("Answer: Oct 2022", "['October 2022']", MONTH_YEAR), 1.0)
        self.assertEqual(score_lenient("Answer: November 2022", "['October 2022']", MONTH_YEAR), 0.0)
        self.assertEqual(score_lenient(None, "[4]", NUMERIC), 0.0)


class Parsing(unittest.TestCase):
    def test_label_set(self):
        q = "In the above data, ... where answer is one of the labels: Business, World, Sports, Sci/Tech."
        self.assertEqual(label_set(q), ["Business", "World", "Sports", "Sci/Tech"])
        self.assertEqual(label_set("no list here"), [])

    def test_gold_answers(self):
        self.assertEqual(gold_answers("['a', 'b']"), ["a", "b"])
        self.assertEqual(gold_answers("[4]"), [4])
        self.assertEqual(gold_answers("[datetime.date(2023, 2, 6)]"), [date(2023, 2, 6)])

    def test_parse_length(self):
        self.assertEqual(parse_length("8k"), 8192)
        self.assertEqual(parse_length("1M"), 1048576)
        self.assertEqual(parse_length("4096"), 4096)


class Sampling(unittest.TestCase):
    rows = [
        {"id": f"{d}{L}{w}{q}", "dataset": d, "context_len": L, "context_window_id": f"{d}{L}{w}",
         "answer_type": "ANSWER_TYPE.NUMERIC" if q % 2 else "ANSWER_TYPE.LABEL", "task_group": "counting"}
        for d in ("a", "b") for L in (1024, 2048) for w in range(2) for q in range(5)
    ]

    def test_per_cell_spreads_over_windows(self):
        picked = [self.rows[i] for i in select(self.rows, per_cell=4, seed=1)]
        self.assertEqual(len(picked), 16)
        per_window = defaultdict(int)
        for r in picked:
            per_window[r["context_window_id"]] += 1
        self.assertEqual(set(per_window.values()), {2})

    def test_deterministic_and_filtered(self):
        self.assertEqual(select(self.rows, per_cell=3, seed=7), select(self.rows, per_cell=3, seed=7))
        self.assertNotEqual(select(self.rows, per_cell=3, seed=7), select(self.rows, per_cell=3, seed=8))
        picked = select(self.rows, datasets={"a"}, lengths={2048}, answer_types={"LABEL"})
        self.assertEqual({(self.rows[i]["dataset"], self.rows[i]["context_len"]) for i in picked}, {("a", 2048)})
        self.assertTrue(all(self.rows[i]["answer_type"].endswith("LABEL") for i in picked))


class OldReadmeRegression(unittest.TestCase):
    """The RLM column of the old README, recomputed from its raw log in git history (commit e9d36ed^)."""

    README_RLM = [0.523, 0.399, 0.403, 0.300, 0.395, 0.280, 0.320, 0.380]
    OFFICIAL_RLM = [0.522, 0.364, 0.403, 0.300, 0.415, 0.280, 0.300, 0.360]

    def setUp(self):
        proc = subprocess.run(["git", "show", "e9d36ed^:rlm_2_clean.log"], cwd=REPO, capture_output=True, text=True)
        if proc.returncode != 0:
            self.skipTest("the old log is not in this checkout's git history")
        self.records = [ast.literal_eval(line[line.index("{"):]) for line in proc.stdout.splitlines() if "{" in line]

    def _by_length(self, scorer):
        by_len = defaultdict(list)
        for r in self.records:
            response = "" if r["response"] is None else str(r["response"])
            by_len[r["context_len"]].append(scorer(response, repr(list(r["golden_answer"])), r["question_type"], r["question"]))
        return [round(sum(v) / len(v), 3) for _, v in sorted(by_len.items())]

    def test_lenient_scorer_reproduces_the_readme(self):
        self.assertEqual(len(self.records), 400)
        self.assertEqual(self._by_length(score_lenient), self.README_RLM)

    def test_official_scorer_on_the_same_log(self):
        self.assertEqual(self._by_length(lambda r, g, t, q: score_official(r, g, t)), self.OFFICIAL_RLM)


if __name__ == "__main__":
    unittest.main()
